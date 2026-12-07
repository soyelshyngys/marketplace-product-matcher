# Evaluation

## Public demo

```sh
python3 evaluate.py --details
python3 evaluate.py --limit 1
```

Eight labeled comparisons from four invented brands train a five-feature linear model with a pairwise logistic loss. Each comparison supplies a query, a known match, and a rival. The features are title trigram similarity, IDF-weighted word overlap, brand agreement, exact model agreement, and part-number conflict. The loss rewards a higher score for the match than for the rival. The nine evaluation scenarios use separate brands and label catalog identity and purchase equivalence independently.

All four methods get the same candidate budget. The hybrid shortlist combines trigram and lexical retrieval with exact brand and part matches. The pairwise model only reorders that shortlist, so comparing those two rows isolates the ranking step. The same purchase policy evaluates the first candidate from each method, checks availability, pack size, configuration, condition, warranty, and included accessories, and requests review when required evidence is missing or contradictory.

| Method, up to 3 candidates | Recall@3 | Top-1 | Approved | Correct / approved | Equivalent purchases missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| IDF-weighted words | 8/8 | 3/8 | 0/9 | n/a | 4/4 |
| Exact brand and model first, then words | 8/8 | 6/8 | 1/9 | 1/1 | 3/4 |
| Hybrid shortlist | 8/8 | 6/8 | 1/9 | 1/1 | 3/4 |
| Pairwise reranker | 8/8 | 7/8 | 1/9 | 1/1 | 3/4 |

Recall and top-1 use the eight queries with a catalog counterpart. Approval coverage uses all nine queries. Misses use the four queries with a labeled equivalent purchase. These are hand-written cases for debugging decisions. The single correct approval provides little evidence about precision on new listings.

- **Keyboard.** The ranker moves the right candidate to first place even though the query lacks its model code. With a one-candidate budget it never sees that candidate. The purchase still needs review because the code is missing.
- **Headphones.** The ranker has both candidates and still puts a same-brand lookalike first. This is a ranking error with the right product available for selection.
- **Work light.** The previous demo approved this pair even though only one package included a charger. Both records omitted accessories. The current policy sends it to review. In the fixture format, an empty accessory list means the listing explicitly specifies none, while a missing field or null means the contents are unknown.

## Original research

The research service used a trained 96-dimensional title encoder, lexical search and manufacturer-part lookup to generate candidates. A separate 17-feature pairwise logistic model ordered up to 30 candidates. Its model freeze recorded 115 training groups, 33 validation groups separated by product identity, and 6,670 signed pairwise examples for fitting. The purchase layer checked versioned seller evidence after ranking.

| Experiment | Recorded result | How to read it |
| --- | --- | --- |
| Known-counterpart ranking | Top-1 was 96/100 for the reranker, 88/100 for lexical IDF, 86/100 for the raw shortlist, 66/100 for part-number search, and 61/100 for the title encoder alone. The shortlist contained the answer in 99/100 cases. | The queries were enriched for part numbers and had a positively located counterpart. The 96/100 result measures ordering in that setting. |
| Ordinary listings | Two reviewers assessed the reranker's first choices on a sample of 40 from 96 preselected incoming queries. They confirmed catalog identity for 1/40 and purchase equivalence for 0/40. | The only identity match had unverified purchase terms. The judgments apply to the ranker's first choices alone. |
| Indexed serving | p95 fell from 9.94 ms to 2.87 ms. | Paired localhost HTTP benchmark on first-seen requests for the 100 known-counterpart queries, with the same frozen ranker. |
| Fresh purchase audit | Two policies approved 119/1,122 and 118/1,122 eligible distinct pairs. On the same 100 sampled approvals, two blinded AI reviewers jointly confirmed 56, identified 6 different purchases, and left 38 unresolved. | The registered target was 95 jointly confirmed approvals out of 100. Even counting all 38 unresolved pairs as correct would yield 94/100. |

The research results are aggregate summaries of recorded runs. The source captures, per-offer judgments and original weights are private. The public checkout reproduces the fictional evaluation above.
