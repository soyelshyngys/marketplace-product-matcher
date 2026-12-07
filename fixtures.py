"""Load the fictional training triples and labeled evaluation scenarios."""

import json
from dataclasses import dataclass
from pathlib import Path

from product_matcher import Catalog, Offer

DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Scenario:
    name: str
    query: Offer
    catalog: Catalog
    catalog_match: str | None
    equivalent_offer: str | None
    reference_note: str | None = None


def load_training() -> tuple[tuple[Offer, Offer, Offer], ...]:
    rows = json.loads((DATA / "train.json").read_text(encoding="utf-8"))
    return tuple((Offer(**row["query"]), Offer(**row["match"]), Offer(**row["rival"])) for row in rows)


def load_scenarios() -> tuple[Scenario, ...]:
    rows = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    return tuple(
        Scenario(
            row["name"],
            Offer(**row["query"]),
            Catalog(tuple(Offer(**candidate) for candidate in row["candidates"])),
            row["catalog_match"],
            row["equivalent_offer"],
            row.get("reference_note"),
        )
        for row in rows
    )
