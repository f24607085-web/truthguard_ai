"""Explainable Multimodal Final Risk Score Calculator.

Formula (both modalities present):
  B = w_t * P_text + w_v * P_image                   (defaults: 0.55, 0.45)
  S = gamma * sqrt(P_text * P_image) if both >= tau  (gamma = 0.10, tau = 0.50)
  R = 100 * min(1.0, B + S)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

from src.config import FusionConfig

RiskTier = Literal["Low Risk", "Moderate Risk", "High Risk"]


@dataclass(frozen=True)
class RiskAssessment:
    final_score: float
    risk_tier: RiskTier
    recommended_action: str
    mode: Literal["multimodal", "text_only", "image_only"]
    text_probability: Optional[float]
    image_probability: Optional[float]
    text_contribution: float
    image_contribution: float
    synergy_bonus: float
    formula_text: str


def _validate_prob(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value}")
    return float(value)


def classify_risk_tier(score: float, cfg: FusionConfig = FusionConfig()) -> tuple[RiskTier, str]:
    if score <= cfg.low_max:
        return "Low Risk", "Credible — no strong anomaly detected; routine monitoring only."
    if score <= cfg.moderate_max:
        return "Moderate Risk", "Needs manual verification — verify primary source and image origin."
    return "High Risk", "Likely misinformation or manipulation — hold for human fact-check review."


def calculate_final_risk(
    text_prob: Optional[float] = None,
    image_prob: Optional[float] = None,
    cfg: FusionConfig = FusionConfig(),
) -> RiskAssessment:
    p_t = _validate_prob(text_prob, "text_prob")
    p_v = _validate_prob(image_prob, "image_prob")

    if p_t is None and p_v is None:
        raise ValueError("Provide at least one modality probability (text_prob or image_prob).")

    if p_t is not None and p_v is None:
        score = round(100.0 * p_t, 2)
        tier, action = classify_risk_tier(score, cfg)
        return RiskAssessment(
            final_score=score, risk_tier=tier, recommended_action=action, mode="text_only",
            text_probability=round(p_t, 4), image_probability=None,
            text_contribution=score, image_contribution=0.0, synergy_bonus=0.0,
            formula_text=f"R = 100 * {p_t:.3f} = {score:.2f} (text-only fallback)",
        )

    if p_v is not None and p_t is None:
        score = round(100.0 * p_v, 2)
        tier, action = classify_risk_tier(score, cfg)
        return RiskAssessment(
            final_score=score, risk_tier=tier, recommended_action=action, mode="image_only",
            text_probability=None, image_probability=round(p_v, 4),
            text_contribution=0.0, image_contribution=score, synergy_bonus=0.0,
            formula_text=f"R = 100 * {p_v:.3f} = {score:.2f} (image-only fallback)",
        )

    assert p_t is not None and p_v is not None
    weight_sum = cfg.text_weight + cfg.image_weight
    if weight_sum <= 0.0:
        raise ValueError("Sum of text_weight and image_weight must be positive.")

    w_t = cfg.text_weight / weight_sum
    w_v = cfg.image_weight / weight_sum
    base_text = w_t * p_t
    base_image = w_v * p_v
    agreement = p_t >= cfg.agreement_threshold and p_v >= cfg.agreement_threshold
    synergy = cfg.synergy_gamma * math.sqrt(p_t * p_v) if agreement else 0.0
    score = round(100.0 * min(1.0, base_text + base_image + synergy), 2)
    tier, action = classify_risk_tier(score, cfg)

    return RiskAssessment(
        final_score=score, risk_tier=tier, recommended_action=action, mode="multimodal",
        text_probability=round(p_t, 4), image_probability=round(p_v, 4),
        text_contribution=round(100.0 * base_text, 2),
        image_contribution=round(100.0 * base_image, 2),
        synergy_bonus=round(100.0 * synergy, 2),
        formula_text=f"R = 100 * min(1, {w_t:.2f}*{p_t:.3f} + {w_v:.2f}*{p_v:.3f} + {synergy:.3f}) = {score:.2f}",
    )