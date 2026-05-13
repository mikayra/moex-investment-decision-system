from __future__ import annotations

import unittest

from app.ml.profiles import available_model_profiles, build_target_summary, get_model_profile


class ModelProfileTests(unittest.TestCase):
    def test_available_profiles_include_balanced_and_roc(self) -> None:
        profile_names = {profile.name for profile in available_model_profiles()}

        self.assertEqual(profile_names, {"balanced", "roc"})

    def test_target_summaries_are_not_empty(self) -> None:
        balanced = get_model_profile("balanced")
        roc = get_model_profile("roc")

        self.assertTrue(balanced.target_summary)
        self.assertTrue(roc.target_summary)
        self.assertIn("рост", build_target_summary("fixed", 4, 0.006, 0.35))


if __name__ == "__main__":
    unittest.main()
