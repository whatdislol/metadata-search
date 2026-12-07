"""One configurable search pipeline: [parse] -> [hard filter] -> first stage -> [rerank] -> [soft filter].

The five methods of the QAM replication (keyword, semantic, rerank, hybrid, qam) and their LLM
preprocessing variants (tag filters, query expansion) are instances of this class with different
parts plugged in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

from .catalog import Catalog
from .data.schema import Product
from .filtering.metadata_filter import FilterReport, MetadataFilter
from .filtering.tag_matcher import TagMatcher
from .query.parser import QueryParser
from .query.tag_parser import TagParser
from .query.schema import ParsedQuery
from .rank.cross_encoder import Scorer
from .rank.dense import DenseRetriever
from .rank.fusion import HybridRetriever, rrf_from_scores


class FirstStage(Protocol):
    ids: list[str]

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray: ...


def _z(x: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance (all zeros if the values are constant)."""
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x, dtype=float)


def _zm(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """z-score over the unmasked entries (masked ones stay as they are)."""
    out = x.astype(float).copy()
    if mask.any():
        out[mask] = _z(out[mask])
    return out


@dataclass
class Hit:
    id: str
    score: float


@dataclass
class SearchResult:
    query: str
    hits: list[Hit]
    parsed: ParsedQuery | None = None
    filter_report: FilterReport | None = None
    n_candidates: int = 0  # products left after filtering (== catalog size if no filter)
    # which catalog products survived the filters (not saved to JSON); used to measure how many relevant ones a filter removed
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "hits": [{"id": h.id, "score": h.score} for h in self.hits],
            "parsed": self.parsed.model_dump() if self.parsed else None,
            "filter_report": self.filter_report.to_dict() if self.filter_report else None,
            "n_candidates": self.n_candidates,
        }


@dataclass
class SearchPipeline:
    name: str
    catalog: Catalog
    first_stage: FirstStage
    parser: QueryParser | TagParser | None = None
    metadata_filter: MetadataFilter | None = None
    tag_matcher: TagMatcher | None = None  # matches LLM-generated free-form tags by text
    reranker: Scorer | None = None
    rerank_depth: int = 100
    # final score = z(cross-encoder) + rerank_blend x z(first-stage score) over the reranked candidates (0 = CE alone)
    rerank_blend: float = 0.0
    rerank_text: Callable[[Product], str] = field(default=lambda p: f"{p.title}. {p.description}")
    gen_weight: float | None = None  # _predict/_explain methods: weight of the generated texts in the first stage
    product_metadata: bool = False  # the product texts searched carry LLM-written metadata tags (_meta methods)

    def search(self, query: str, k: int = 10, parsed: ParsedQuery | None = None) -> SearchResult:
        if parsed is None and self.parser is not None:
            parsed = self.parser.parse(query)
        return self._run(query, k, parsed)

    def search_many(self, queries: Sequence[str], k: int = 10, progress: bool = False) -> list[SearchResult]:
        """Parses all queries in parallel first (the slow, LLM-bound part), then searches.
        progress: show a per-query bar (with the cross-encoder pairs scored so far when it caches)."""
        parsed: list[ParsedQuery | None] = (
            list(self.parser.parse_many(list(queries))) if self.parser else [None] * len(queries)
        )
        pairs = list(zip(queries, parsed))
        if not progress:
            return [self._run(q, k, p) for q, p in pairs]
        try:
            from tqdm import tqdm
        except ImportError:
            return [self._run(q, k, p) for q, p in pairs]
        out: list[SearchResult] = []
        misses0 = getattr(self.reranker, "misses", None)
        with tqdm(pairs, desc=self.name, unit="query") as bar:
            for q, p in bar:
                out.append(self._run(q, k, p))
                if misses0 is not None:
                    bar.set_postfix(new_ce_pairs=self.reranker.misses - misses0, refresh=False)
        return out

    # ------------------------------------------------------------------ private

    def _with_generated(self, stage, query: str, texts, mask: np.ndarray) -> np.ndarray:
        """First-stage scores with the generated texts: z(query) + gen_weight x z(grade-weighted mean of the
        texts' scores). In a hybrid only the dense part gets them (BM25 searches the query alone), then RRF."""
        if isinstance(stage, HybridRetriever):
            arrays = [
                self._with_generated(s, query, texts, mask) if isinstance(s, DenseRetriever) else s.scores(query, mask)
                for s in stage.sources
            ]
            return rrf_from_scores(arrays, stage.k, mask)
        w = np.array([max(t.weight, 0.0) for t in texts], dtype=float)
        sims = np.stack([stage.scores(t.text, mask) for t in texts])
        mixed = (w[:, None] * sims).sum(axis=0) / w.sum() if w.sum() > 0 else sims.mean(axis=0)
        return _zm(stage.scores(query, mask), mask) + self.gen_weight * _zm(mixed, mask)

    def _run(self, query: str, k: int, parsed: ParsedQuery | None) -> SearchResult:
        n = len(self.catalog)
        mask = np.ones(n, dtype=bool)
        report: FilterReport | None = None
        semantic_q = query
        if parsed is not None:
            if self.metadata_filter is not None and parsed.semantic_text.strip():
                # the paper's fixed-field QAM searches the query with the filter terms removed
                semantic_q = parsed.semantic_text
            if self.metadata_filter is not None:
                mask, report = self.metadata_filter.apply(parsed.filters)

        boost: np.ndarray | None = None
        if self.tag_matcher is not None and parsed is not None and parsed.tags:
            match = self.tag_matcher.apply(parsed.tags, mask)
            mask, boost = match.mask, match.boost
            steps = (report.steps if report else []) + match.steps
            report = FilterReport(total=n, remaining=int(mask.sum()), steps=steps)

        gen = self.gen_weight is not None and parsed is not None and bool(parsed.generated)
        if parsed is not None and parsed.expansion:
            semantic_q = f"{semantic_q}. {parsed.expansion}"  # query expansion; reranker still sees `query`
        soft = boost is not None and self.tag_matcher.mode == "soft"
        if gen:
            raw = self._with_generated(self.first_stage, semantic_q, parsed.generated, mask)
        else:
            raw = self.first_stage.scores(semantic_q, mask)
        scores = np.where(mask, raw, -np.inf)
        # a soft filter reorders a candidate list, so without a second stage it still needs one longer than k
        second = self.reranker is not None or soft
        # the second stage (cross-encoder and/or soft tag blend) reorders only the top `rerank_depth`; when more
        # than that is asked for (e.g. R@1000), the rest follow in first-stage order below them
        depth = self.rerank_depth if second else k
        order = np.argsort(-scores, kind="stable")[: max(depth, k)]
        order = order[np.isfinite(scores[order])]
        head, tail = (order[:depth], order[depth:]) if second else (order, order[:0])

        if self.reranker is not None and len(head):
            docs = [self.rerank_text(self.catalog.products[i]) for i in head]
            # the cross-encoder sees the FULL original query, as in the paper
            ranking = np.asarray(self.reranker.score(query, docs), dtype=float)
            if self.rerank_blend:
                ranking = _z(ranking) + self.rerank_blend * _z(scores[head])
        else:
            ranking = scores[head]  # the first stage decides the order
        if soft and len(head):
            # soft tag filter: blend the tag similarity into the score that decides the order
            ranking = _z(ranking) + self.tag_matcher.weight * _z(boost[head])
        if second and len(head):
            resort = np.argsort(-ranking, kind="stable")
            head, final = head[resort], ranking[resort]
            if len(tail):
                # below every reranked product, keeping the first-stage gaps between the tail's products
                tail_scores = final.min() - 1.0 - (scores[tail[0]] - scores[tail])
                order, final = np.concatenate([head, tail]), np.concatenate([final, tail_scores])
            else:
                order = head
        else:
            final = ranking

        hits = [
            Hit(self.catalog.ids[i], float(s)) for i, s in zip(order[:k], final[:k])
        ]
        return SearchResult(query, hits, parsed, report, int(mask.sum()), mask)
