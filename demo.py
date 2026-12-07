"""Show the catalog ranking and purchase decision on three fictional cases."""

from fixtures import load_scenarios, load_training
from product_matcher import assess_purchase, fit_ranker


def main() -> None:
    weights = fit_ranker(load_training())
    for case in load_scenarios()[:3]:
        baseline = case.catalog.rank_by_words(case.query)
        exact_first = case.catalog.rank_by_words(case.query, exact_model_first=True)
        ranked = case.catalog.rank(case.query, weights)
        decision = assess_purchase(case.query, ranked)
        print(case.name)
        print(f"  Query: {case.query.title}")
        if baseline:
            print(f"  Word search: {baseline[0].offer.title}")
        if exact_first:
            print(f"  Exact model + words: {exact_first[0].offer.title}")
        if decision.candidate:
            result = decision.candidate
            print(f"  Reranked: {result.offer.title} (score {result.score:.2f})")
        print(f"  Purchase: {decision.status}")
        for evidence in decision.evidence:
            print(f"  {evidence}")
        print()


if __name__ == "__main__":
    main()
