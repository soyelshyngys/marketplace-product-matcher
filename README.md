# Marketplace Product Matcher

Given a listing from one retailer, find the corresponding product at another and check whether the two offers describe the same purchase. A model code can identify a radio while leaving open whether the listing sells one radio or five.

## Run locally

From a checkout with Python 3.12 or newer. The demo uses the standard library and runs offline.

```sh
python3 demo.py
python3 evaluate.py --details
python3 -m unittest -v
```

The first case in the demo uses fictional FableRelay radios. Word search picks the **FR-520** because its title shares more words with the query. The reranker puts the **FR-510** first. The purchase policy then sends it to review because the query is a five-pack and the candidate is a single unit.

## Code and results

- [Ranking](product_matcher/ranking.py) combines character trigrams, weighted word overlap and model identifiers to shortlist candidates. A pairwise logistic model reranks the shortlist.
- [Purchase policy](product_matcher/purchase.py) checks explicit model, pack size, configuration, condition, stock and warranty on the top candidate.
- [Training and evaluation data](data/) contain fictional offers. The model fits eight labeled comparisons at launch, then runs on nine scenarios with separate brands and labels.

On the fictional set, word search, exact-model search with a lexical fallback, and the learned reranker place the correct SKU first on **3/8**, **6/8**, and **7/8** queries with a known counterpart, respectively. The learned pipeline still approves a wrong purchase when both records omit the charger. [Evaluation and failure cases](docs/evaluation.md)

The original research system used a 96-dimensional title encoder and a separate learned reranker. It placed the correct SKU first on **96/100** known-counterpart queries versus **88/100** for word search. In a fresh audit of 100 automatic purchase approvals, two blinded AI reviewers jointly confirmed **56**, identified **6** different purchases and left **38** unresolved. [Research methods and scope](docs/evaluation.md#original-research)
