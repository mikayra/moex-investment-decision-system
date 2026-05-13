from __future__ import annotations

import unittest

from app.config import get_settings
from app.flow_runner import build_deployments


class FlowRunnerTests(unittest.TestCase):
    def test_build_deployments_uses_named_cron_schedules(self) -> None:
        settings = get_settings()

        update_deployment, retrain_deployment = build_deployments()
        update_schedule = update_deployment.schedules[0].schedule
        retrain_schedule = retrain_deployment.schedules[0].schedule

        self.assertEqual(update_deployment.name, "daily-market-update")
        self.assertEqual(retrain_deployment.name, "weekly-model-retrain")
        self.assertEqual(str(update_schedule.cron), settings.prefect_update_cron)
        self.assertEqual(str(retrain_schedule.cron), settings.prefect_retrain_cron)
        self.assertEqual(update_schedule.timezone, settings.prefect_timezone)
        self.assertEqual(retrain_schedule.timezone, settings.prefect_timezone)


if __name__ == "__main__":
    unittest.main()
