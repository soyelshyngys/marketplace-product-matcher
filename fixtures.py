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


def load_offer(row: dict) -> Offer:
    accessories = row.get("included_accessories")
    if accessories is None:
        return Offer(**row)
    if not isinstance(accessories, list) or not all(isinstance(item, str) for item in accessories):
        raise ValueError(f"Offer {row['sku']} needs an array of accessory names or null")
    return Offer(**(row | {"included_accessories": tuple(accessories)}))


def load_scenarios() -> tuple[Scenario, ...]:
    rows = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    return tuple(
        Scenario(
            row["name"],
            load_offer(row["query"]),
            Catalog(tuple(load_offer(candidate) for candidate in row["candidates"])),
            row["catalog_match"],
            row["equivalent_offer"],
            row.get("reference_note"),
        )
        for row in rows
    )
