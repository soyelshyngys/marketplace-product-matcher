"""Compare ranking and purchase decisions on labeled fictional offers."""

import argparse
from dataclasses import dataclass

from fixtures import Scenario, load_scenarios, load_training
from product_matcher import Decision, RankedOffer, assess_purchase, fit_ranker


@dataclass(frozen=True)
class Outcome:
    candidate_skus: tuple[str, ...]
    purchase: Decision

    @property
    def top_sku(self) -> str | None:
        return self.candidate_skus[0] if self.candidate_skus else None

    @property
    def approved_sku(self) -> str | None:
        return self.top_sku if self.purchase.status == "equivalent" else None


def evaluate_case(case: Scenario, weights: tuple[float, ...], limit: int) -> dict[str, Outcome]:
    methods: dict[str, list[RankedOffer]] = {
        "Words": case.catalog.rank_by_words(case.query)[:limit],
        "Exact model + words": case.catalog.rank_by_words(case.query, exact_model_first=True)[:limit],
        "Hybrid shortlist": case.catalog.retrieve(case.query, limit),
        "Pairwise ranker": case.catalog.rank(case.query, weights, limit),
    }
    return {
        method: Outcome(tuple(row.offer.sku for row in ranked), assess_purchase(case.query, ranked))
        for method, ranked in methods.items()
    }


def print_summary(
    cases: tuple[Scenario, ...], results: list[dict[str, Outcome]], limit: int,
) -> None:
    match_count = sum(case.catalog_match is not None for case in cases)
    equivalent_count = sum(case.equivalent_offer is not None for case in cases)
    print(f"Fictional evaluation | {len(cases)} queries | {match_count} with a counterpart | candidate limit {limit}")
    print(
        f"{'Ranker':<22} {'Recall@' + str(limit):>10} {'Top-1':>7}"
        f" {'Approved':>9} {'Correct/approved':>17} {'Missed equivalents':>19}"
    )
    for method in results[0]:
        paired = [(case, outcomes[method]) for case, outcomes in zip(cases, results, strict=True)]
        retrieved = sum(case.catalog_match in row.candidate_skus for case, row in paired)
        top_hits = sum(case.catalog_match is not None and case.catalog_match == row.top_sku for case, row in paired)
        approved = sum(row.approved_sku is not None for _, row in paired)
        correct = sum(row.approved_sku is not None and row.approved_sku == case.equivalent_offer for case, row in paired)
        print(
            f"{method:<22} {f'{retrieved}/{match_count}':>10} {f'{top_hits}/{match_count}':>7}"
            f" {f'{approved}/{len(cases)}':>9} {f'{correct}/{approved}' if approved else 'n/a':>17}"
            f" {f'{equivalent_count - correct}/{equivalent_count}':>19}"
        )


def print_case(case: Scenario, outcomes: dict[str, Outcome]) -> None:
    print(f"\n{case.name}")
    print(f"  Expected catalog SKU: {case.catalog_match or 'none'}")
    print(f"  Equivalent purchase SKU: {case.equivalent_offer or 'none'}")
    if case.reference_note:
        print(f"  {case.reference_note}")
    for method, row in outcomes.items():
        purchase = f"approved {row.approved_sku}" if row.approved_sku else "review"
        retrieval = f"[{', '.join(row.candidate_skus)}]"
        print(f"  {method}: {retrieval} | {purchase}")
    for item in outcomes["Pairwise ranker"].purchase.evidence:
        print(f"  Pairwise purchase evidence: {item}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=3, help="Maximum candidates per method (default: 3).")
    parser.add_argument("--details", action="store_true", help="Show candidates and purchase evidence for each query.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    cases = load_scenarios()
    weights = fit_ranker(load_training())
    results = [evaluate_case(case, weights, args.limit) for case in cases]
    print_summary(cases, results, args.limit)

    if args.details:
        for case, outcomes in zip(cases, results, strict=True):
            print_case(case, outcomes)


if __name__ == "__main__":
    main()
