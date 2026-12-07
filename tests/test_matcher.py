import unittest
from dataclasses import replace

from fixtures import load_scenarios, load_training
from product_matcher import Catalog, Offer, assess_purchase, fit_ranker
from product_matcher.offers import normalize


class ProductMatcherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = load_training()
        cls.weights = fit_ranker(cls.training)
        cls.cases = {case.name: case for case in load_scenarios()}

    def test_training_and_evaluation_use_disjoint_brands(self):
        training_brands = {normalize(offer.brand) for triple in self.training for offer in triple}
        evaluation_brands = {
            normalize(offer.brand) for case in self.cases.values() for offer in (case.query, *case.catalog.offers)
        }
        self.assertTrue(training_brands.isdisjoint(evaluation_brands))

    def test_reranker_finds_right_model_but_purchase_policy_catches_pack_size(self):
        case = self.cases["Same model, different pack"]
        words = case.catalog.rank_by_words(case.query)
        self.assertNotEqual(words[0].offer.sku, case.catalog_match)
        ranked = case.catalog.rank(case.query, self.weights)
        self.assertEqual(ranked[0].offer.sku, case.catalog_match)
        decision = assess_purchase(case.query, ranked)
        self.assertEqual(decision.status, "review")
        self.assertIn("Pack size differs (FICTION-A-101: 5, FICTION-B-201: 1).", decision.evidence)

    def test_reranker_can_only_reorder_retrieved_candidates(self):
        case = self.cases["Model code missing from the query"]
        shortlist = case.catalog.retrieve(case.query, limit=3)
        reranked = case.catalog.rank(case.query, self.weights, limit=3)
        self.assertNotEqual(shortlist[0].offer.sku, case.catalog_match)
        self.assertEqual(reranked[0].offer.sku, case.catalog_match)
        self.assertCountEqual([row.offer.sku for row in shortlist], [row.offer.sku for row in reranked])
        self.assertNotEqual(case.catalog.rank(case.query, self.weights, limit=1)[0].offer.sku, case.catalog_match)

    def test_missing_or_conflicting_purchase_evidence_goes_to_review(self):
        for name in (
            "Refurbished offer",
            "Model code missing from the query",
            "Out of stock",
            "Warranty missing on the matching listing",
        ):
            with self.subTest(case=name):
                case = self.cases[name]
                decision = assess_purchase(case.query, case.catalog.rank(case.query, self.weights))
                self.assertEqual(decision.status, "review")

    def test_matching_purchase_fields_are_equivalent(self):
        case = self.cases["Same model and purchase fields"]
        decision = assess_purchase(case.query, case.catalog.rank(case.query, self.weights))
        self.assertEqual(decision.status, "equivalent")
        self.assertEqual(decision.candidate.offer.sku, case.equivalent_offer)

    def test_missing_counterpart_retains_near_miss_for_review(self):
        case = self.cases["Missing counterpart"]
        decision = assess_purchase(case.query, case.catalog.rank(case.query, self.weights))
        self.assertEqual(decision.candidate.offer.sku, "FICTION-B-204")
        self.assertEqual(decision.status, "review")

    def test_blank_configuration_goes_to_review(self):
        case = self.cases["Same model and purchase fields"]
        incomplete = replace(case.catalog.offers[0], configuration="  ")
        ranked = Catalog((incomplete,)).rank(case.query, self.weights)
        decision = assess_purchase(case.query, ranked)
        self.assertEqual(decision.status, "review")
        self.assertIn("Configuration is missing on at least one listing.", decision.evidence)

    def test_missing_accessory_evidence_blocks_work_light_approval(self):
        case = self.cases["Charger omitted from the declared fields"]
        ranked = case.catalog.rank(case.query, self.weights)
        self.assertEqual(ranked[0].offer.sku, case.catalog_match)
        decision = assess_purchase(case.query, ranked)
        self.assertEqual(decision.status, "review")
        self.assertIn("Included accessories are missing on at least one listing.", decision.evidence)

    def test_declared_charger_does_not_match_explicitly_empty_accessories(self):
        case = self.cases["Charger omitted from the declared fields"]
        query = replace(case.query, included_accessories=("charger",))
        target = replace(case.catalog.offers[0], included_accessories=())
        decision = assess_purchase(query, Catalog((target,)).rank(query, self.weights))
        self.assertEqual(decision.status, "review")
        self.assertIn("Included accessories differ (M-A1: charger, M-B1: none).", decision.evidence)

    def test_nonempty_catalog_without_retrieval_signal_returns_no_candidate(self):
        query = Offer("A", "zzz", "zzz", "Z9")
        catalog = Catalog((Offer("B", "qqq", "qqq", "Q9"),))
        self.assertEqual(catalog.rank_by_words(query), [])
        self.assertEqual(catalog.rank(query, self.weights), [])
        self.assertIsNone(assess_purchase(query, catalog.rank(query, self.weights)).candidate)

    def test_empty_catalog_goes_to_review_without_candidate(self):
        case = self.cases["Same model, different pack"]
        decision = assess_purchase(case.query, Catalog(()).rank(case.query, self.weights))
        self.assertIsNone(decision.candidate)
        self.assertEqual(decision.status, "review")
