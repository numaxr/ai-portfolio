import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from geo_assistant import Assistant, GEOCODE, LOCAL_LLM


class AssistantTests(unittest.TestCase):
    def test_default_is_offline_and_cited(self):
        fetch = Mock(side_effect=AssertionError("network not allowed"))
        result = Assistant(fetch=fetch).ask("Where is Teatro Massimo?")
        self.assertIn("Piazza Verdi", result.text)
        self.assertEqual([source.id for source in result.sources], ["massimo"])
        self.assertEqual(result.mode, "extractive")
        fetch.assert_not_called()

    def test_accent_and_follow_up(self):
        assistant = Assistant()
        self.assertEqual(assistant.ask("Ballarò").sources[0].id, "ballaro")
        self.assertEqual(assistant.ask("Where is it?").sources[0].id, "ballaro")
        self.assertEqual(assistant.ask("Orto Botanico").sources[0].id, "botanical")
        self.assertEqual(assistant.ask("Tell me more about it.").sources[0].id, "botanical")

    def test_refuses_missing_and_volatile_information(self):
        assistant = Assistant()
        for question in ("quantum entanglement", "Is Teatro Massimo open today?", "Ballarò opening hours?"):
            with self.subTest(question=question):
                result = assistant.ask(question)
                self.assertEqual(result.mode, "unanswered")
                self.assertEqual(result.sources, [])

    def test_wrong_city_does_not_send_any_query_or_ground_to_palermo(self):
        fetch = Mock()
        result = Assistant(city="Monreale", online_geocode=True, fetch=fetch).ask("market")
        self.assertIsNone(result.city)
        self.assertFalse(result.sources)
        fetch.assert_not_called()

    def test_geocoding_is_explicit_and_never_uses_user_question(self):
        fetch = Mock(return_value={"results": [
            {"name": "Palermo", "country_code": "AR", "latitude": -34.58, "longitude": -58.42},
            {"name": "Palermo", "country_code": "IT", "latitude": 38.116, "longitude": 13.36},
        ]})
        assistant = Assistant(online_geocode=True, fetch=fetch)
        result = assistant.ask("What about the opera near a private address?")
        self.assertEqual(result.city.country_code, "IT")
        self.assertEqual(result.city.provider, "Open-Meteo / GeoNames")
        self.assertIn("name=Palermo", fetch.call_args.args[0])
        self.assertTrue(fetch.call_args.args[0].startswith(GEOCODE))
        self.assertNotIn("private", fetch.call_args.args[0])
        assistant.ask("Market")
        self.assertEqual(fetch.call_count, 1)

    def test_geocoding_failure_falls_back_to_bundle(self):
        fetch = Mock(side_effect=OSError("timeout"))
        result = Assistant(online_geocode=True, fetch=fetch).ask("Market")
        self.assertIn("unavailable", result.city.provider)
        self.assertEqual(result.sources[0].id, "ballaro")

    def test_optional_generation_is_local_and_citations_are_validated(self):
        fetch = Mock(return_value={"message": {"content": "See Piazza Verdi [massimo]."}})
        assistant = Assistant(ollama_model="gemma3:1b", fetch=fetch)
        result = assistant.ask("opera")
        self.assertEqual(result.mode, "local-ollama")
        self.assertEqual(result.sources[0].id, "massimo")
        self.assertEqual(fetch.call_args.args[0], LOCAL_LLM)
        fetch.return_value = {"message": {"content": "Unknown place [invalid]."}}
        result = assistant.ask("opera")
        self.assertEqual(result.mode, "extractive-fallback")
        self.assertNotIn("[invalid]", result.text)

    def test_option_rejects_cloud_tags(self):
        with self.assertRaisesRegex(ValueError, "Choose a local"):
            Assistant(ollama_model="gpt-oss:120b-cloud")

    def test_unrelated_question_clears_previous_context(self):
        assistant = Assistant()
        assistant.ask("opera")
        assistant.ask("quantum entanglement")
        self.assertFalse(assistant.ask("Where is it?").sources)

    def test_cli_json_and_interactive_entrypoints(self):
        script = Path(__file__).resolve().parents[1] / "geo_assistant.py"
        run = subprocess.run([sys.executable, str(script), "--json", "What is the opera house?"],
                             capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(run.stdout)["sources"][0]["id"], "massimo")
        run = subprocess.run([sys.executable, str(script)], input="Ballarò\nWhere is it?\n/quit\n",
                             capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.count("Corso Tukory"), 2)

    def test_tracing_disabled_explicitly(self):
        with patch("geo_assistant.tracing_context", autospec=True) as tracing:
            Assistant().ask("opera")
        tracing.assert_called_once_with(enabled=False)


if __name__ == "__main__":
    unittest.main()
