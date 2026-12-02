"""Texts the LLM writes for a query so the dense first stage can search them next to the query.

  predict            products the shopper might want, each graded 3 / 2 / 1 for how well it matches the query
  explain            an explanation of the query, written like the description of a matching product
  predict_explain    both: the graded products AND one explanation of the query (half the weight each)
  predict_described  predicted products, each with its own description ("name. description")

The pipeline scores each text against every product and adds z(grade-weighted mean similarity) x
retrieval.generation.weight to z(query similarity) (for hybrid: in its dense part only). The cross-encoder
still sees only the original query.
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel, Field, field_validator

from ..llm import LLM, LLMError, complete_json, parse_reply
from .schema import ParsedQuery, WeightedText

log = logging.getLogger(__name__)

KINDS = ("predict", "explain", "predict_explain", "predict_described")

_SYSTEM = "You help the search engine of an online shop. Reply with a JSON object only."

_GRADES = (
    "Give each product a grade for how well it matches the query: 3 = what the query asks for, "
    "2 = related and plausibly wanted, 1 = only a loose match. Use a range of grades: at least one 3, "
    "and some 2s and 1s when the query allows."
)
_RULES = "Use only what the query states or makes very likely: no brands, sizes, numbers or prices it does not mention."

_TASK = {
    "predict": (
        "List {n} products a shopper who types this query might want, as short product names the way a "
        "shop lists them (2-6 words). " + _GRADES + " " + _RULES +
        '\nReply as {{"products": [{{"name": ..., "grade": 3}}, ...]}}.'
    ),
    "explain": (
        "Explain in 2-3 sentences what this shopper is looking for, written like the description of a "
        "product that would match: the kind of product, what it is used for, and its typical features and "
        "materials. " + _RULES + '\nReply as {{"explanation": ...}}.'
    ),
    "predict_explain": (
        "List {n} products a shopper who types this query might want, as short product names the way a "
        "shop lists them (2-6 words). " + _GRADES + " Then explain in 2-3 sentences what this shopper is "
        "looking for, written like the description of a product that would match: the kind of product, what "
        "it is used for, and its typical features and materials. " + _RULES +
        '\nReply as {{"products": [{{"name": ..., "grade": 3}}, ...], "explanation": ...}}.'
    ),
    "predict_described": (
        "List {n} products a shopper who types this query might want, as short product names the way a "
        "shop lists them (2-6 words), each with a 1-2 sentence explanation written like that product's "
        "description (what it is, what it is for, typical features). " + _GRADES + " " + _RULES +
        '\nReply as {{"products": [{{"name": ..., "grade": 3, "explanation": ...}}, ...]}}.'
    ),
}

_EXAMPLE_QUERY = "complete home office makeover"
_EXAMPLE = {
    "predict": {"products": [
        {"name": "ergonomic office chair", "grade": 3}, {"name": "standing desk", "grade": 3},
        {"name": "LED desk lamp", "grade": 2}, {"name": "monitor stand", "grade": 2},
        {"name": "area rug", "grade": 1},
    ]},
    "explain": {"explanation": (
        "Furniture and accessories to set up a comfortable, productive workspace at home: a desk and an "
        "ergonomic chair, good task lighting, and storage and organisers that keep the room tidy."
    )},
    "predict_described": {"products": [
        {"name": "ergonomic office chair", "grade": 3,
         "explanation": "Adjustable desk chair with lumbar support and padded seat for long working hours."},
        {"name": "standing desk", "grade": 3,
         "explanation": "Height-adjustable desk that switches between sitting and standing."},
        {"name": "LED desk lamp", "grade": 2,
         "explanation": "Dimmable task light with adjustable arm for reading and screen work."},
        {"name": "area rug", "grade": 1,
         "explanation": "Soft floor rug that adds warmth and colour to a room."},
    ]},
}


_EXAMPLE["predict_explain"] = {**_EXAMPLE["predict"], **_EXAMPLE["explain"]}


class _Product(BaseModel):
    name: str = ""
    grade: int = 1
    explanation: str = ""

    @field_validator("grade", mode="before")
    @classmethod
    def _grade(cls, v):
        try:
            return min(max(int(float(v)), 1), 3)
        except (TypeError, ValueError):
            return 1


class _Reply(BaseModel):
    products: list[_Product] = Field(default_factory=list)
    explanation: str = ""


def build_prompt(kind: str, query: str, n_products: int = 5) -> str:
    example = json.dumps(_EXAMPLE[kind], ensure_ascii=False)
    task = _TASK[kind].format(n=n_products)
    return f"{task}\n\nExample.\nQuery: {_EXAMPLE_QUERY}\n{example}\n\nNow the real query.\nQuery: {query}"


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def to_texts(kind: str, reply: _Reply, n_products: int) -> list[WeightedText]:
    """The texts to search, each with its weight: a product's grade; an explanation 1 on its own, or, next
    to predicted products, the sum of their grades (so the explanation and the products count half each)."""
    expl = _clean(reply.explanation) if kind in ("explain", "predict_explain") else ""
    if kind == "explain":
        return [WeightedText(text=expl)] if expl else []
    out: list[WeightedText] = []
    seen: set[str] = set()
    for p in reply.products:
        name = _clean(p.name)
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        desc = _clean(p.explanation) if kind == "predict_described" else ""
        out.append(WeightedText(text=f"{name}. {desc}" if desc else name, weight=float(p.grade)))
        if len(out) >= n_products:
            break
    if expl:
        out.append(WeightedText(text=expl, weight=sum(t.weight for t in out) or 1.0))
    return out


class GenParser:
    """Asks the LLM for predicted products and/or an explanation of the query (one call per query)."""

    def __init__(self, llm: LLM, kind: str, n_products: int = 5, retries: int = 2) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.llm, self.kind, self.n_products, self.retries = llm, kind, int(n_products), retries
        self.system = _SYSTEM
        self.expand = False
        self.n_failures = 0  # queries that fell back to "nothing generated"

    def _parsed(self, query: str, reply: _Reply) -> ParsedQuery:
        return ParsedQuery(semantic_text=query, generated=to_texts(self.kind, reply, self.n_products))

    def parse(self, query: str) -> ParsedQuery:
        try:
            reply = complete_json(self.llm, build_prompt(self.kind, query, self.n_products), _Reply,
                                  system=self.system, retries=self.retries)
            return self._parsed(query, reply)
        except LLMError as e:
            log.warning("Generation (%s) failed for %r (%s); searching the query alone", self.kind, query, e)
            self.n_failures += 1
            return ParsedQuery(semantic_text=query)

    def parse_many(self, queries: list[str]) -> list[ParsedQuery]:
        replies = self.llm.complete_many(
            [build_prompt(self.kind, q, self.n_products) for q in queries],
            system=self.system, schema=_Reply.model_json_schema(),
        )
        out: list[ParsedQuery] = []
        for q, raw in zip(queries, replies):
            try:
                out.append(self._parsed(q, parse_reply(raw, _Reply)))
            except ValueError:
                out.append(self.parse(q))
        return out
