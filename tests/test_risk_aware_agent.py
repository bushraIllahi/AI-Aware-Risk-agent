import unittest

from risk_aware_agent import RiskAwareAgent, authorize_recommendation


class RiskAwareAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = RiskAwareAgent()

    def test_confident_normal_prediction_recommends_monitoring(self):
        decision = self.agent.assess("Normal", 0.90)

        self.assertEqual(decision.risk_level, "low")
        self.assertEqual(decision.recommendation, "continue_monitoring")
        self.assertFalse(decision.requires_human_review)

    def test_attack_confidence_boundaries_select_safe_recommendations(self):
        medium = self.agent.assess("Mirai", 0.60)
        high = self.agent.assess("Anomaly", 0.90)

        self.assertEqual(medium.recommendation, "enhanced_monitoring_and_verify")
        self.assertEqual(high.recommendation, "alert_and_recommend_containment")

    def test_missing_low_or_disagreeing_predictions_abstain(self):
        decisions = [
            self.agent.assess("Anomaly", None),
            self.agent.assess("Anomaly", 0.59),
            self.agent.assess("Anomaly", 0.99, model_disagreement=True),
            self.agent.assess("Normal", 0.89),
        ]

        for decision in decisions:
            with self.subTest(decision=decision):
                self.assertEqual(decision.risk_level, "uncertain")
                self.assertEqual(decision.recommendation, "human_review")
                self.assertTrue(decision.requires_human_review)

    def test_invalid_confidence_and_thresholds_are_rejected(self):
        for confidence in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    self.agent.assess("Anomaly", confidence)

        with self.assertRaises(ValueError):
            RiskAwareAgent(review_threshold=0.9, high_risk_threshold=0.6)

    def test_authorization_requires_human_approval_role_and_allowlisted_action(self):
        decision = self.agent.assess("Anomaly", 0.95)

        self.assertFalse(authorize_recommendation(
            decision, ["security_analyst"], [decision.recommendation]
        ))
        self.assertFalse(authorize_recommendation(
            decision, ["viewer"], [decision.recommendation], human_approved=True
        ))
        self.assertFalse(authorize_recommendation(
            decision, ["security_analyst"], ["block_all_traffic"],
            human_approved=True,
        ))
        self.assertTrue(authorize_recommendation(
            decision, ["security_analyst"], [decision.recommendation],
            human_approved=True,
        ))


if __name__ == "__main__":
    unittest.main()
