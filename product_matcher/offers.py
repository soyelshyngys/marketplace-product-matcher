"""The listing fields shared by search and purchase checks."""

import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Offer:
    sku: str
    title: str
    brand: str
    part: str
    pack_size: int | None = None
    configuration: str | None = None
    condition: str | None = None
    orderable: bool | None = None
    warranty_months: int | None = None
    included_accessories: tuple[str, ...] | None = None


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


def same_model(left: Offer, right: Offer) -> bool:
    brand, part = normalize(left.brand), normalize(left.part)
    return bool(brand and part and brand == normalize(right.brand) and part == normalize(right.part))
