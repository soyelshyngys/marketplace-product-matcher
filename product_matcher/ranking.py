"""Candidate generation and pairwise ranking for catalog identity."""

import re
from collections import Counter
from dataclasses import dataclass
from math import exp, fsum, log, sqrt, sumprod

from .offers import Offer, normalize, same_model


def words(title: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]+", normalize(title)))


def trigrams(title: str) -> frozenset[str]:
    text = " " + normalize(title) + " "
    return frozenset(text[i : i + 3] for i in range(len(text) - 2))


@dataclass(frozen=True)
class RankedOffer:
    offer: Offer
    score: float


# These features score catalog identity. The checkout fields have their own policy.
FEATURES = ("title_similarity", "word_overlap", "same_brand", "same_model", "part_conflict")


class Catalog:
    def __init__(self, offers: tuple[Offer, ...]):
        self._by_sku = {offer.sku: offer for offer in offers}
        if len(self._by_sku) != len(offers):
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
        features = {}
        for offer in self.offers:
            target_chars = self.trigrams[offer.sku]
            target_part = normalize(offer.part)
            same_brand = bool(source_brand) and source_brand == normalize(offer.brand)
            features[offer.sku] = (
                len(source_chars & target_chars) / max(1, sqrt(len(source_chars) * len(target_chars))),
                self.word_overlap(source_words, self.words[offer.sku]),
                float(same_brand),
                float(same_brand and bool(source_part) and source_part == target_part),
                float(bool(source_part and target_part) and source_part != target_part),
            )
        return features

    def word_overlap(self, left: frozenset[str], right: frozenset[str]) -> float:
        shared = fsum(self.idf.get(word, self.unknown_idf) for word in left & right)
        total = fsum(self.idf.get(word, self.unknown_idf) for word in left | right)
        return shared / total if total else 0.0

    def rank_by_words(self, query: Offer, *, exact_model_first: bool = False) -> list[RankedOffer]:
        query_words = words(query.title)
        rows = []
        for offer in self.offers:
            exact = exact_model_first and same_model(query, offer)
            overlap = self.word_overlap(query_words, self.words[offer.sku])
            if exact or overlap > 0:
                rows.append((not exact, RankedOffer(offer, overlap)))
        rows.sort(key=lambda item: (item[0], -item[1].score, item[1].offer.sku))
        return [row for _, row in rows]

    def _shortlist(self, features: dict[str, tuple[float, ...]], limit: int) -> list[RankedOffer]:
        if limit < 0:
            raise ValueError("Candidate limit must be non-negative")
        priority: Counter[str] = Counter()
        for feature in (0, 1):
            hits = (sku for sku, values in features.items() if values[feature] > 0)
            ranking = sorted(hits, key=lambda sku: (-features[sku][feature], sku))
            for rank, sku in enumerate(ranking[:limit], 1):
                priority[sku] += 1 / (25 + rank)
        for sku, values in features.items():
            if values[3]:
                priority[sku] += 1
        shortlist = sorted(priority, key=lambda sku: (-priority[sku], sku))[:limit]
        return [RankedOffer(self._by_sku[sku], priority[sku]) for sku in shortlist]

    def retrieve(self, query: Offer, limit: int = 30) -> list[RankedOffer]:
        """Return the shortlist in retrieval order, before applying the learned scores."""
        return self._shortlist(self.features(query), limit)

    def rank(self, query: Offer, weights: tuple[float, ...], limit: int = 30) -> list[RankedOffer]:
        features = self.features(query)
        shortlist = self._shortlist(features, limit)
        ranked = [RankedOffer(row.offer, sumprod(weights, features[row.offer.sku])) for row in shortlist]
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
