"""Compare candidate ranking and purchase outcomes on labeled fictional offers."""

import argparse
from dataclasses import dataclass

from fixtures import Scenario, load_scenarios, load_training
from product_matcher import RankedOffer, assess_purchase, fit_ranker


@dataclass(frozen=True)
class Outcome:
    top_sku: str | None
    approved_sku: str | None


def outcome(case: Scenario, ranked: list[RankedOffer]) -> Outcome:
    decision = assess_purchase(case.query, ranked)
    top_sku = decision.candidate.offer.sku if decision.candidate else None
    return Outcome(top_sku, top_sku if decision.status == "equivalent" else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Show each top SKU and purchase approval.")
    args = parser.parse_args()

    cases = load_scenarios()
    weights = fit_ranker(load_training())
    methods = ("Words", "Exact model + words", "Pairwise ranker")
    results: dict[str, list[Outcome]] = {method: [] for method in methods}
    for case in cases:
        ranked_lists = (
            case.catalog.rank_by_words(case.query),
            case.catalog.rank_by_words(case.query, exact_model_first=True),
            case.catalog.rank(case.query, weights),
        )
        for method, ranked in zip(methods, ranked_lists, strict=True):
            results[method].append(outcome(case, ranked))

    match_count = sum(case.catalog_match is not None for case in cases)
    equivalent_count = sum(case.equivalent_offer is not None for case in cases)
    print(f"Fictional evaluation | {len(cases)} queries | {match_count} with a catalog counterpart")
    print(f"{'Ranker':<22} {'Top-1':>7} {'Approved':>10} {'Wrong approvals':>17} {'Missed equivalents':>19}")
    for method, outcomes in results.items():
        paired = list(zip(cases, outcomes, strict=True))
        correct = sum(case.catalog_match is not None and case.catalog_match == row.top_sku for case, row in paired)
        approved = sum(row.approved_sku is not None for row in outcomes)
        wrong = sum(row.approved_sku is not None and row.approved_sku != case.equivalent_offer for case, row in paired)
        missed = sum(
            case.equivalent_offer is not None and case.equivalent_offer != row.approved_sku for case, row in paired
        )
        print(
            f"{method:<22} {f'{correct}/{match_count}':>7} {f'{approved}/{len(cases)}':>10}"
            f" {wrong:>17} {f'{missed}/{equivalent_count}':>19}"
        )

    if args.details:
        for index, case in enumerate(cases):
            print(f"\n{case.name}")
            print(f"  Expected catalog SKU: {case.catalog_match or 'none'}")
            print(f"  Equivalent purchase SKU: {case.equivalent_offer or 'none'}")
            if case.reference_note:
                print(f"  {case.reference_note}")
            for method, outcomes in results.items():
                row = outcomes[index]
                purchase = f"approved {row.approved_sku}" if row.approved_sku else "review"
                print(f"  {method}: {row.top_sku or 'no candidate'} | {purchase}")


if __name__ == "__main__":
    main()
