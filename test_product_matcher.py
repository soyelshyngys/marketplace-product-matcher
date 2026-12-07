import unittest
from dataclasses import replace

from demo import examples, training_examples
from product_matcher import Catalog, assess_purchase, fit_ranker


class ProductMatcherTest(unittest.TestCase):
    def setUp(self):
        self.weights = fit_ranker(training_examples())

    def test_same_model_with_different_pack_goes_to_review(self):
        _, query, catalog = examples()[0]
        ranked = catalog.rank(query, self.weights)
        self.assertEqual(ranked[0].offer.sku, "FICTION-B-201")
        decision = assess_purchase(query, ranked)
        self.assertEqual(decision.status, "review")
        self.assertIn("Pack size differs (FICTION-A-101: 5, FICTION-B-201: 1).", decision.evidence)

    def test_matching_checkout_fields_are_equivalent(self):
        _, query, catalog = examples()[1]
        decision = assess_purchase(query, catalog.rank(query, self.weights))
        self.assertEqual(decision.status, "equivalent")

    def test_missing_counterpart_or_missing_warranty_goes_to_review(self):
        _, query, catalog = examples()[2]
        decision = assess_purchase(query, catalog.rank(query, self.weights))
        self.assertEqual(decision.candidate.offer.sku, "FICTION-B-204")
        self.assertEqual(decision.status, "review")
        unknown_warranty = Catalog((replace(query, warranty_months=None),))
        decision = assess_purchase(query, unknown_warranty.rank(query, self.weights))
        self.assertIn("Warranty months is missing on at least one listing.", decision.evidence)
        self.assertEqual(decision.status, "review")

    def test_empty_catalog_goes_to_review_without_candidate(self):
        _, query, _ = examples()[0]
        decision = assess_purchase(query, Catalog(()).rank(query, self.weights))
        self.assertIsNone(decision.candidate)
        self.assertEqual(decision.status, "review")


if __name__ == "__main__":
    unittest.main()
