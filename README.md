# Marketplace Product Matcher

Can a shopper order the same thing from two stores? This independent ML engineering project searches a retailer catalog for a corresponding SKU, then checks what each listing actually promises.

## Run the demo

```sh
python3 demo.py
```

Python 3.12+ and the standard library are enough. Try the fictional radio bridge: the best result has the same model code, but one listing sells **five radios** and the other sells **one**. The purchase goes to review with the reason. The demo also covers a confirmed match and a missing counterpart.

The demo shortlists candidates using title fragments, weighted word overlap, and manufacturer model codes. A small pairwise logistic ranker learns from fictional match/rival comparisons at launch. The purchase check compares declared pack size, configuration, condition, availability, and warranty. All fixtures are fictional. The research system uses a trained 96-dimensional title encoder and separately evaluated purchase policies.

## Recorded research results

| Evaluation | Result |
|---|---|
| Rank the correct SKU first when a counterpart is known to exist | **96/100** with the research reranker, **88/100** with word search |
| First-seen query latency in a paired local HTTP benchmark | Indexed ranking reduced p95 from **9.94 ms to 2.87 ms** |
| Fresh audit of automatic purchase approvals across two Kazakhstan retailers | Two blinded AI reviewers jointly confirmed **56/100**. They found 6 different purchases and left 38 unresolved. The target was 95/100. |

These are results from the original research runs. The fictional demo illustrates how ranking and purchase verification work together.

```sh
python3 -m unittest -v
```
