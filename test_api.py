import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app
from factory import Registry, train
from fastapi.testclient import TestClient


class ApiTests(unittest.TestCase):
    def test_serves_only_a_deployed_version_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            path = str(Path(tmp) / "models.db")
            with patch.dict("os.environ", {"MODEL_DB": path}):
                request = {"features": [30]}
                self.assertEqual(client.post("/demo/predict", json=request).status_code, 404)
                registry = Registry(path)
                rows = [([float(i)], int(i > 29)) for i in range(60)]
                version = registry.register("demo", train(["signal"], rows, {}))
                registry.transition("approve", "demo", version)
                registry.transition("deploy", "demo", version)
                response = client.post("/demo/predict", json=request)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["version"], version)
                response = client.post("/demo/drift", json={"rows": [[999]] * 10})
                self.assertTrue(response.json()["signals"][0]["flagged"])
                self.assertEqual(
                    client.post("/demo/predict", json={"features": [1, 2]}).status_code, 422
                )
