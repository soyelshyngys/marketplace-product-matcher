"""Rank seller listings and assess purchase equivalence from declared fields."""

from collections import Counter
from dataclasses import dataclass
from math import exp, fsum, log, sqrt, sumprod
import re
import unicodedata


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


def words(title: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]+", normalize(title)))


def trigrams(title: str) -> frozenset[str]:
    text = " " + normalize(title) + " "
    return frozenset(text[i : i + 3] for i in range(len(text) - 2))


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


@dataclass(frozen=True)
class RankedOffer:
    offer: Offer
    score: float


@dataclass(frozen=True)
class Decision:
    candidate: RankedOffer | None
    status: str
    evidence: tuple[str, ...]


def same_model(left: Offer, right: Offer) -> bool:
    brand, part = normalize(left.brand), normalize(left.part)
    return bool(brand and part and brand == normalize(right.brand) and part == normalize(right.part))


# These features score catalog identity. The checkout fields have their own policy.
FEATURES = ("title_similarity", "word_overlap", "same_brand", "same_model", "part_conflict")


class Catalog:
    def __init__(self, offers: tuple[Offer, ...]):
        if len({offer.sku for offer in offers}) != len(offers):
            raise ValueError("Each catalog SKU must be unique")
        self.offers = offers
        self.words = {offer.sku: words(offer.title) for offer in offers}
        self.trigrams = {offer.sku: trigrams(offer.title) for offer in offers}
        counts = Counter(word for tokens in self.words.values() for word in tokens)
        self.idf = {word: 1 + log((len(offers) + 1) / (count + 1)) for word, count in counts.items()}
        self.unknown_idf = 1 + log(len(offers) + 1)

    def features(self, query: Offer) -> dict[str, tuple[float, ...]]:
        source_words, source_chars = words(query.title), trigrams(query.title)
        source_brand, source_part = normalize(query.brand), normalize(query.part)
        return {
            offer.sku: (
                len(source_chars & self.trigrams[offer.sku])
                / max(1, sqrt(len(source_chars) * len(self.trigrams[offer.sku]))),
                self.word_overlap(source_words, self.words[offer.sku]),
                float(bool(source_brand) and source_brand == normalize(offer.brand)),
                float(same_model(query, offer)),
                float(bool(source_part and offer.part) and source_part != normalize(offer.part)),
            )
            for offer in self.offers
        }

    def word_overlap(self, left: frozenset[str], right: frozenset[str]) -> float:
        shared = fsum(self.idf.get(word, self.unknown_idf) for word in left & right)
        total = fsum(self.idf.get(word, self.unknown_idf) for word in left | right)
        return shared / total if total else 0.0

    def rank(self, query: Offer, weights: tuple[float, ...], limit: int = 30) -> list[RankedOffer]:
        features = self.features(query)
        by_title = sorted(self.offers, key=lambda offer: (-features[offer.sku][0], offer.sku))
        by_words = sorted(self.offers, key=lambda offer: (-features[offer.sku][1], offer.sku))
        priority: Counter[str] = Counter()
        for ranking in (by_title, by_words):
            for rank, offer in enumerate(ranking[:limit], 1):
                priority[offer.sku] += 1 / (25 + rank)
        for offer in self.offers:
            if same_model(query, offer):
                priority[offer.sku] += 1
        shortlist = sorted(priority, key=lambda sku: (-priority[sku], sku))[:limit]
        offers_by_sku = {offer.sku: offer for offer in self.offers}
        ranked = [RankedOffer(offers_by_sku[sku], sumprod(weights, features[sku])) for sku in shortlist]
        return sorted(ranked, key=lambda row: (-row.score, row.offer.sku))


def fit_ranker(examples: tuple[tuple[Offer, Offer, Offer], ...]) -> tuple[float, ...]:
    """Fit a regularized pairwise logistic model to (query, match, rival) triples."""
    if not examples:
        raise ValueError("Training needs at least one labeled comparison")
    differences = []
    for query, match, rival in examples:
        features = Catalog((match, rival)).features(query)
        differences.append(tuple(a - b for a, b in zip(features[match.sku], features[rival.sku], strict=True)))

    weights = [0.0] * len(FEATURES)
    for _ in range(200):
        gradient = [0.05 * weight for weight in weights]
        for delta in differences:
            # The loss is -log(sigmoid(score(match) - score(rival))).
            factor = 1 / (1 + exp(sumprod(weights, delta))) / len(differences)
            for i, value in enumerate(delta):
                gradient[i] -= factor * value
        weights = [weight - 0.25 * step for weight, step in zip(weights, gradient, strict=True)]
    return tuple(weights)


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
        if left is None or right is None:
            issues.append(f"{label} is missing on at least one listing.")
        elif left != right:
            issues.append(f"{label} differs ({query.sku}: {left}, {other.sku}: {right}).")
    if issues:
        return Decision(candidate, "review", tuple(issues))
    return Decision(candidate, "equivalent", ("Model, pack, configuration, condition, availability, and warranty agree.",))
