"""Run a local catalog search on wholly fictional products and sellers."""

from dataclasses import replace

from product_matcher import Catalog, Offer, assess_purchase, fit_ranker


def training_examples() -> tuple[tuple[Offer, Offer, Offer], ...]:
    rows = (
        ("PineCircuit", "PC-Q80", "PC-Q82", "managed network switch eight ports", "8-port managed switch"),
        ("MistralBench", "MB-T45", "MB-T46", "digital temperature controller", "controller temperature display"),
        ("AmberArray", "AA-F12", "AA-F14", "desk camera 1080p", "USB video camera"),
        ("QuartzHaven", "QH-D31", "QH-D33", "portable backup drive", "external mobile drive"),
    )
    families = tuple(
        (
            Offer(f"TRAIN-{i}-A", f"{brand} {part} {short}", brand, part),
            Offer(f"TRAIN-{i}-B", f"{alternate} {brand} {part}", brand, part),
            Offer(f"TRAIN-{i}-C", f"{brand} {rival} {short}", brand, rival),
        )
        for i, (brand, part, rival, short, alternate) in enumerate(rows, 1)
    )
    examples = []
    for i, (query, match, lookalike) in enumerate(families):
        unrelated = families[(i + 1) % len(families)][1]
        examples.append((query, match, lookalike))
        # Known training identities still supply supervision when part metadata is blank.
        examples.append(tuple(replace(offer, part="") for offer in (query, match, unrelated)))
    return tuple(examples)


def examples() -> tuple[tuple[str, Offer, Catalog], ...]:
    radio = Offer(
        "FICTION-A-101", "FableRelay FR-510 outdoor bridge, five radios", "FableRelay", "FR-510",
        pack_size=5, configuration="outdoor bridge, 5 GHz", condition="new", orderable=True, warranty_months=12,
    )
    single_radio = Offer(
        "FICTION-B-201", "Outdoor wireless bridge FR-510 by FableRelay, single unit", "FableRelay", "FR-510",
        pack_size=1, configuration="outdoor bridge, 5 GHz", condition="new", orderable=True, warranty_months=12,
    )
    other_radio = Offer(
        "FICTION-B-202", "FableRelay FR-520 outdoor bridge, five radios", "FableRelay", "FR-520",
        pack_size=5, configuration="outdoor bridge, 5 GHz", condition="new", orderable=True, warranty_months=12,
    )
    monitor = Offer(
        "FICTION-A-102", "ClearFern CF-24D1, 24-inch IPS monitor", "ClearFern", "CF-24D1",
        pack_size=1, configuration="24-inch IPS", condition="new", orderable=True, warranty_months=24,
    )
    other_monitor_listing = Offer(
        "FICTION-B-203", "ClearFern desktop display CF-24D1", "ClearFern", "CF-24D1",
        pack_size=1, configuration="24-inch IPS", condition="new", orderable=True, warranty_months=24,
    )
    near_miss = Offer(
        "FICTION-B-204", "ClearFern CF-24D2, 24-inch VA monitor", "ClearFern", "CF-24D2",
        pack_size=1, configuration="24-inch VA", condition="new", orderable=True, warranty_months=24,
    )
    catalog = Catalog((single_radio, other_radio, other_monitor_listing, near_miss))
    return (
        ("Same model, different pack", radio, catalog),
        ("Same model and purchase fields", monitor, catalog),
        ("Missing counterpart", monitor, Catalog((single_radio, other_radio, near_miss))),
    )


def main() -> None:
    weights = fit_ranker(training_examples())
    for heading, query, catalog in examples():
        decision = assess_purchase(query, catalog.rank(query, weights))
        print(heading)
        print(f"  Query: {query.sku} | {query.title}")
        if decision.candidate:
            found = decision.candidate
            print(f"  Top result: {found.offer.sku} | {found.offer.title} | rank score {found.score:.2f}")
        print(f"  Decision: {decision.status}")
        for evidence in decision.evidence:
            print(f"  {evidence}")
        print()


if __name__ == "__main__":
    main()
