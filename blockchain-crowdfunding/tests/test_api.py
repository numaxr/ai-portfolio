import unittest

from fastapi.testclient import TestClient

from crowdfund.api import app

GOAL = 10**18
HALF = GOAL // 2


class CampaignTests(unittest.TestCase):
    def setUp(self):
        manager = TestClient(app)
        self.client = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)

    def campaign(self, goal=GOAL, duration=60):
        response = self.client.post("/campaigns", json={
            "account_slot": 0, "goal_wei": str(goal), "duration_seconds": duration
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def action(self, campaign, verb, slot, **body):
        return self.client.post(f"/campaigns/{campaign}/{verb}", json={"account_slot": slot, **body})

    def advance(self):
        response = self.client.post("/demo/time", json={"seconds": 61})
        self.assertEqual(response.status_code, 200, response.text)

    def test_api_starts_and_has_no_network_config(self):
        health = self.client.get("/health").json()
        self.assertEqual(health["network"], "in-memory-test-only")
        self.assertTrue(health["contract"].startswith("0x"))

    def test_successful_funding_and_creator_claim(self):
        campaign = self.campaign()
        self.assertEqual(self.action(campaign, "fund", 1, value_wei=str(HALF)).status_code, 200)
        result = self.action(campaign, "fund", 2, value_wei=str(HALF))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["raised_wei"], str(GOAL))
        self.assertEqual(self.action(campaign, "claim", 0).status_code, 409)
        self.advance()
        self.assertEqual(self.action(campaign, "claim", 1).status_code, 409)
        self.assertEqual(self.action(campaign, "refund", 1).status_code, 409)
        chain = app.state.chain
        self.assertEqual(chain.web3.eth.get_balance(chain.contract.address), GOAL)
        claim = self.action(campaign, "claim", 0)
        self.assertEqual(claim.status_code, 200, claim.text)
        self.assertEqual(claim.json()["status"], "claimed")
        self.assertEqual(chain.web3.eth.get_balance(chain.contract.address), 0)

    def test_missed_goal_can_refund_each_contributor(self):
        campaign = self.campaign()
        for donor in (1, 2):
            self.assertEqual(self.action(campaign, "fund", donor, value_wei=str(HALF // 2)).status_code, 200)
        self.advance()
        detail = self.client.get(f"/campaigns/{campaign}").json()
        self.assertEqual(detail["status"], "refundable")
        self.assertEqual(self.action(campaign, "claim", 0).status_code, 409)
        for donor in (1, 2):
            result = self.action(campaign, "refund", donor)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["refunded_wei"], str(HALF // 2))
        chain = app.state.chain
        self.assertEqual(chain.web3.eth.get_balance(chain.contract.address), 0)

    def test_input_validation_and_missing_campaign(self):
        self.assertEqual(self.client.get("/campaigns/-1").status_code, 404)
        self.assertEqual(self.client.get("/campaigns/10").status_code, 404)
        campaign = self.campaign()
        self.assertEqual(self.action(campaign, "fund", 1, value_wei=0).status_code, 422)

    def test_synthetic_model_api(self):
        campaign = self.campaign(25 * GOAL, 72 * 3600)
        response = self.client.post(f"/campaigns/{campaign}/risk", json={
            "description_words": 20, "update_count": 1
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("Not a real fraud score", response.json()["notice"])
        self.assertTrue(0 <= response.json()["synthetic_label_score"] <= 1)
        report = self.client.get("/demo/model").json()
        self.assertEqual(report["dataset"], "synthetic-only")
        self.assertEqual(report["test_samples"], 500)
        self.assertTrue(0 <= report["test_roc_auc"] <= 1)


if __name__ == "__main__":
    unittest.main()
