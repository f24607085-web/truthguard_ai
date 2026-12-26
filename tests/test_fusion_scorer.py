"""Unit tests for TruthGuard AI's explainable Final Risk Score calculator."""

import unittest

from src.config import FusionConfig
from src.models.fusion_scorer import calculate_final_risk


class TestFusionScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = FusionConfig(
            text_weight=0.55,
            image_weight=0.45,
            synergy_gamma=0.10,
            agreement_threshold=0.50,
            low_max=34.0,
            moderate_max=64.0,
        )

    def test_low_risk_multimodal(self) -> None:
        res = calculate_final_risk(0.10, 0.15, self.cfg)
        self.assertEqual(res.mode, "multimodal")
        self.assertEqual(res.synergy_bonus, 0.0)
        self.assertAlmostEqual(res.final_score, 12.25, places=2)
        self.assertEqual(res.risk_tier, "Low Risk")

    def test_high_risk_triggers_synergy_and_caps_at_100(self) -> None:
        res = calculate_final_risk(0.95, 0.92, self.cfg)
        self.assertGreater(res.synergy_bonus, 0.0)
        self.assertEqual(res.final_score, 100.0)
        self.assertEqual(res.risk_tier, "High Risk")

    def test_single_modality_fallbacks(self) -> None:
        txt_only = calculate_final_risk(text_prob=0.58, image_prob=None, cfg=self.cfg)
        self.assertEqual(txt_only.mode, "text_only")
        self.assertAlmostEqual(txt_only.final_score, 58.0, places=2)
        self.assertEqual(txt_only.risk_tier, "Moderate Risk")

        img_only = calculate_final_risk(text_prob=None, image_prob=0.22, cfg=self.cfg)
        self.assertEqual(img_only.mode, "image_only")
        self.assertAlmostEqual(img_only.final_score, 22.0, places=2)
        self.assertEqual(img_only.risk_tier, "Low Risk")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            calculate_final_risk(None, None, self.cfg)
        with self.assertRaises(ValueError):
            calculate_final_risk(1.2, 0.3, self.cfg)


if __name__ == "__main__":
    unittest.main()