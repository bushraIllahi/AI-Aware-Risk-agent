"""Risk assessment and response authorization for IDS predictions.

The agent produces recommendations only. It never performs network actions.
"""

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Union


_NORMAL_LABELS = frozenset({"0", "benign", "normal"})
_SUPPORTED_RECOMMENDATIONS = frozenset({
    "continue_monitoring",
    "enhanced_monitoring_and_verify",
    "alert_and_recommend_containment",
})


@dataclass(frozen=True)
class AgentDecision:
    predicted_label: Union[str, int]
    confidence: Optional[float]
    risk_level: str
    recommendation: str
    rationale: str
    requires_human_review: bool


class RiskAwareAgent:
    """Convert classifier predictions into conservative response proposals."""

    def __init__(
        self,
        review_threshold: float = 0.60,
        high_risk_threshold: float = 0.90,
    ) -> None:
        if not 0 <= review_threshold < high_risk_threshold <= 1:
            raise ValueError(
                "Thresholds must satisfy 0 <= review_threshold "
                "< high_risk_threshold <= 1."
            )
        self.review_threshold = review_threshold
        self.high_risk_threshold = high_risk_threshold

    def assess(
        self,
        predicted_label: Union[str, int],
        confidence: Optional[float],
        model_disagreement: bool = False,
    ) -> AgentDecision:
        """Return a recommendation; missing confidence always leads to review."""
        if confidence is not None:
            if isinstance(confidence, bool):
                raise ValueError("Confidence must be a number between 0 and 1.")
            confidence = float(confidence)
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Confidence must be a finite number between 0 and 1.")

        if model_disagreement or confidence is None or confidence < self.review_threshold:
            reason = (
                "Models disagree; abstain pending human review."
                if model_disagreement
                else "Confidence is missing or below the review threshold; abstain."
            )
            return AgentDecision(
                predicted_label, confidence, "uncertain", "human_review",
                reason, True,
            )

        is_normal = str(predicted_label).strip().casefold() in _NORMAL_LABELS
        if is_normal:
            if confidence >= self.high_risk_threshold:
                return AgentDecision(
                    predicted_label, confidence, "low", "continue_monitoring",
                    "High-confidence normal prediction; continue monitoring.",
                    False,
                )
            return AgentDecision(
                predicted_label, confidence, "uncertain", "human_review",
                "Normal prediction did not meet the high-confidence threshold.",
                True,
            )

        if confidence >= self.high_risk_threshold:
            return AgentDecision(
                predicted_label, confidence, "high",
                "alert_and_recommend_containment",
                "High-confidence attack prediction; alert and recommend containment.",
                False,
            )
        return AgentDecision(
            predicted_label, confidence, "medium",
            "enhanced_monitoring_and_verify",
            "Attack prediction needs verification before any response.",
            False,
        )


def authorize_recommendation(
    decision: AgentDecision,
    principal_roles: Iterable[str],
    approved_actions: Iterable[str],
    human_approved: bool = False,
) -> bool:
    """Check a proposal against an external RBAC decision and human approval.

    This function reports authorization only; it does not execute the action.
    The caller must supply roles and permissions from its trusted identity
    provider, not from agent-generated content.
    """
    if decision.requires_human_review or not human_approved:
        return False

    roles = {role.strip().casefold() for role in principal_roles}
    if "security_analyst" not in roles:
        return False

    return (
        decision.recommendation in _SUPPORTED_RECOMMENDATIONS
        and decision.recommendation in set(approved_actions)
    )
