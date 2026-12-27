import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from urllib.error import HTTPError
from unittest.mock import patch

import main
from agent import run_agent
from groq_client import GROQ_MODEL, GroqClient
from model_api import ModelAPIError


KEY = "gsk_test_placeholder"


def response(data):
    return io.BytesIO(json.dumps(data).encode())


class GroqTests(unittest.TestCase):
    def test_groq_calls_the_documented_endpoint_with_local_tools(self):
        reply = {"role": "assistant", "content": "Jawaban."}
        with patch("model_api.urlopen", return_value=response({"choices": [{"message": reply}]})) as send:
            self.assertEqual(GroqClient(KEY).complete([]), reply)

        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(request.unredirected_hdrs["Authorization"], f"Bearer {KEY}")
        self.assertNotIn(KEY, request.data.decode())
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "openai/gpt-oss-20b")
        self.assertEqual([tool["function"]["name"] for tool in payload["tools"]],
                         ["search_documentation", "analyze_code"])

    def test_foreign_key_is_rejected_locally(self):
        with patch("model_api.urlopen") as send, self.assertRaises(ModelAPIError) as error:
            GroqClient("xai-test-secret")

        self.assertIn("console.groq.com", str(error.exception))
        self.assertNotIn("xai-test-secret", str(error.exception))
        send.assert_not_called()

    def test_rate_limit_ends_the_agent_turn_without_retry(self):
        limit = HTTPError("https://api.groq.com", 429, "Rate limit", None, io.BytesIO(KEY.encode()))
        with patch("model_api.urlopen", side_effect=limit) as send:
            result = run_agent("Apa itu array?", GroqClient(KEY).complete)

        self.assertEqual(result["status"], "quota_limit")
        self.assertIn("Groq", result["answer"])
        self.assertNotIn(KEY, result["answer"])
        self.assertEqual(send.call_count, 1)

    def test_check_api_uses_groq_and_reports_the_model(self):
        listing = response({"data": [{"id": GROQ_MODEL, "active": True}]})
        reply = response({"choices": [{"message": {"content": "OK"}}]})
        output = io.StringIO()
        with patch.object(sys, "argv", ["main.py", "--check-api", "--provider", "groq"]):
            with patch("main.read_api_key", return_value=KEY) as read_key:
                with patch("model_api.urlopen", side_effect=[listing, reply]) as send, redirect_stdout(output):
                    self.assertEqual(main.main(), 0)

        read_key.assert_called_once_with("Groq", "GROQ_API_KEY")
        self.assertEqual(send.call_count, 2)
        self.assertIn(GROQ_MODEL, output.getvalue())
        self.assertNotIn(KEY, output.getvalue())


if __name__ == "__main__":
    unittest.main()
