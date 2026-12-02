import tempfile
import unittest
from pathlib import Path

from factory import Registry, drift, probability, train


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.rows = [([float(i)], int(i > 29)) for i in range(60)]

    def test_reproducibility_and_quality(self):
        model = train(["signal"], self.rows, {"source": "synthetic"})
        self.assertEqual(model, train(["signal"], self.rows, {"source": "synthetic"}))
        self.assertGreater(model["metrics"]["roc_auc"], 0.9)
        self.assertGreater(probability(model, [55]), probability(model, [5]))
        self.assertTrue(drift(model, [[999]])[0]["flagged"])

    def test_approval_deploy_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp) / "models.db")
            a = registry.register("demo", train(["signal"], self.rows, {}, seed=1))
            b = registry.register("demo", train(["signal"], self.rows, {}, seed=2))
            with self.assertRaisesRegex(ValueError, "approved"):
                registry.transition("deploy", "demo", a)
            for version in (a, b):
                registry.transition("approve", "demo", version)
                registry.transition("deploy", "demo", version)
            self.assertEqual(registry.active("demo")[0], b)
            registry.transition("rollback", "demo")
            self.assertEqual(registry.active("demo")[0], a)

    def test_low_quality_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp) / "models.db")
            model = train(["signal"], self.rows, {})
            model["metrics"]["roc_auc"] = 0.5
            version = registry.register("demo", model)
            with self.assertRaisesRegex(ValueError, "below"):
                registry.transition("approve", "demo", version)
