"""Check declared purchase terms for the highest-ranked offer."""

from dataclasses import dataclass
from typing import Literal

from .offers import Offer, normalize, same_model
from .ranking import RankedOffer


@dataclass(frozen=True)
class Decision:
    candidate: RankedOffer | None
    status: Literal["equivalent", "review"]
    evidence: tuple[str, ...]


def normalized_accessories(items: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if items is None:
        return None
    normalized = tuple(sorted(normalize(item) for item in items))
    return normalized if all(normalized) else None


def assess_purchase(query: Offer, ranked: list[RankedOffer]) -> Decision:
    if not ranked:
        return Decision(None, "review", ("The destination catalog returned no candidate.",))
    candidate = ranked[0]
    other = candidate.offer
    issues = []
    if not same_model(query, other):
        issues.append("The listings lack a shared explicit brand and model.")
    if query.orderable is not True or other.orderable is not True:
        issues.append("Both listings must explicitly be orderable.")
    for label, left, right in (
        ("Pack size", query.pack_size, other.pack_size),
        ("Configuration", query.configuration, other.configuration),
        ("Condition", query.condition, other.condition),
        ("Warranty months", query.warranty_months, other.warranty_months),
    ):
        normalized_left = normalize(left) if isinstance(left, str) else left
        normalized_right = normalize(right) if isinstance(right, str) else right
        if normalized_left in (None, "") or normalized_right in (None, ""):
            issues.append(f"{label} is missing on at least one listing.")
        elif normalized_left != normalized_right:
            issues.append(f"{label} differs ({query.sku}: {left}, {other.sku}: {right}).")
    source_accessories = normalized_accessories(query.included_accessories)
    target_accessories = normalized_accessories(other.included_accessories)
    if source_accessories is None or target_accessories is None:
        issues.append("Included accessories are missing on at least one listing.")
    elif source_accessories != target_accessories:
        source_description = ", ".join(source_accessories) or "none"
        target_description = ", ".join(target_accessories) or "none"
        issues.append(f"Included accessories differ ({query.sku}: {source_description}, {other.sku}: {target_description}).")
    if issues:
        return Decision(candidate, "review", tuple(issues))
    return Decision(
        candidate, "equivalent", ("Model, pack, configuration, condition, availability, warranty, and accessories agree.",)
    )
