# Evaluation

## Run the public demo evaluation

```sh
python3 evaluate.py --details
```

The public code fits a five-feature linear model with a pairwise logistic loss. Each training row supplies a query, a known match, and a rival. The loss rewards a higher score for the match than for the rival. The model uses title trigram similarity, weighted word overlap, brand agreement, exact model agreement, and part-number conflict. Its raw score orders candidates. Purchase decisions use the same field checks for all three rankers.

The eight comparisons in [train.json](../data/train.json) cover four invented brands. The nine scenarios in [evaluation.json](../data/evaluation.json) use different brands. Each scenario labels the catalog counterpart and the equivalent purchase separately. A null label means the corresponding item or equivalent purchase is absent from the candidate set.

| Ranker | Top-1 with counterpart | Approved | Wrong approvals | Equivalent purchases missed |
| --- | ---: | ---: | ---: | ---: |
| IDF-weighted word overlap | 3/8 | 1/9 | 1 | 4/4 |
| Exact brand and model first, then word overlap | 6/8 | 2/9 | 1 | 3/4 |
| Pairwise reranker | 7/8 | 2/9 | 1 | 3/4 |

Top-1 uses the eight queries where the target catalog contains the labeled model. The purchase columns include all nine queries. Misses use the four queries with a labeled equivalent as their denominator. An approval counts as wrong if the approved SKU differs from the labeled equivalent, including when the label is absent.

- **Radios.** The exact-model baseline and learned ranker both correct word search. Both send the single unit to review for the five-pack query.
- **Keyboards.** With a missing model code, the learned ranker puts the correct brand first. The purchase policy still asks for review. On a similar-looking pair of headphones from the same brand, all three rank the wrong model first.
- **Work light.** All three approve offers with matching recorded fields. The fixture's reference label records a charger that only one seller includes. The public policy has no accessories field, so this difference escapes it.

These are hand-written diagnostic scenarios. They show how the system behaves on specific inputs and are too small and deliberately selected to estimate real-world quality.

## Original research

The research pipeline combined a trained 96-dimensional title encoder with word search and a manufacturer-part lookup. A separate 17-feature pairwise logistic model ordered the top 30 candidates. Training used 115 fitting product groups and 33 validation groups, separated by product identity. A purchase policy checked versioned seller evidence after ranking.

| Experiment | Recorded result | Scope |
| --- | --- | --- |
| Known-counterpart ranking | 96/100 reranker, 88/100 lexical IDF, 66/100 part-number search, 61/100 title encoder alone | The catalog contained the correct SKU for each query. This measures ranking. |
| Ordinary-listing holdout | 1/40 top results verified as the exact product | These queries came from ordinary retailer inventory, where a counterpart could be absent. |
| Indexed serving | p95 fell from 9.94 ms to 2.87 ms | Paired localhost HTTP benchmark on first-seen requests for the 100 registered queries, using the same ranker weights. |
| Fresh purchase audit | 119/1,122 and 118/1,122 distinct pairs approved by the two policies. The same 100 sampled approvals yielded 56 confirmed, 6 different and 38 unresolved. | Two blinded AI reviewers graded purchase equivalence independently. The prespecified bar was 95 jointly confirmed approvals out of 100. |

The figures above summarize recorded research runs. This checkout reproduces the fictional evaluation. It contains no retailer captures or original model weights.
