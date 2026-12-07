# Marketplace Product Matcher

A cross-retailer matcher that ranks catalog candidates and checks whether the top offer describes the same purchase. Two offers can share a model code while selling different quantities, configurations, or accessories.

## Run locally

From a checkout with Python 3.12 or newer. The demo runs offline with the standard library.

```sh
python3 demo.py
python3 evaluate.py --details
python3 -m unittest -v
```

In the demo, word search ranks the fictional **FR-520** radio first. The exact-model baseline and the learned ranker both recover the **FR-510**. The purchase policy sends it to review because one listing is a five-pack and the other is a single unit.

## What the evaluations found

- **Runnable demo.** On eight fictional queries with a known counterpart, the hybrid shortlist puts six correct SKUs first. The learned ranker puts seven first using the same candidates. With a one-candidate limit, both get six. On the full nine-query set, the learned pipeline approves one correct purchase and sends eight to review. [Demo evaluation](docs/evaluation.md#public-demo)
- **Original research.** The learned reranker placed the correct SKU first on **96/100** part-enriched queries with known counterparts, versus **88/100** for word search. In a separate ordinary-listing sample, reviewers confirmed catalog identity for **1/40** of its first choices and purchase equivalence for **0/40**. A later audit of 100 automatic purchase approvals yielded **56 confirmed, 6 different, and 38 unresolved**. [Research protocol and results](docs/evaluation.md#original-research)

[Candidate retrieval and ranking](product_matcher/ranking.py) · [Purchase evidence policy](product_matcher/purchase.py) · [Fictional fixtures](data/)
