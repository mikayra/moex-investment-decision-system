from __future__ import annotations

import logging
import unittest

from fastapi.testclient import TestClient

from app.api.main import app


class ApiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._logging_disable_level = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        logging.disable(cls._logging_disable_level)

    def test_health_endpoint_returns_ok(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_info_endpoint_declares_telegram_interface(self) -> None:
        response = self.client.get("/info")
        payload = response.json()

        self.assertEqual(response.status_code, 200)
        self.assertIn("Telegram Bot", payload["user_interface"])
        self.assertIn("/predict/{ticker}", payload["primary_endpoints"])
        self.assertIn("balanced", payload["model_profiles"])
        self.assertIn("roc", payload["model_profiles"])


if __name__ == "__main__":
    unittest.main()
