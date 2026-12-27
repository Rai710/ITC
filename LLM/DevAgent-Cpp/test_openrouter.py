import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import main
from agent import run_agent
from model_api import ModelAPIError
from openrouter_client import OPENROUTER_FREE_MODEL, OpenRouterClient


KEY = "sk-or-dummy"
FREE_MODEL = "google/gemma-4-26b-a4b-it:free"


def response(data):
    return io.BytesIO(json.dumps(data).encode())


class OpenRouterTests(unittest.TestCase):
    def test_free_router_requests_tools_and_enforces_a_zero_price_ceiling(self):
        completion = {"model": FREE_MODEL, "choices": [{"message": {"content": "Jawaban."}}]}
        with patch("model_api.urlopen", return_value=response(completion)) as send:
            with self.assertLogs("devagent", level="INFO") as logs:
                self.assertEqual(OpenRouterClient(KEY).complete([]), {"content": "Jawaban."})

        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.unredirected_hdrs["Authorization"], f"Bearer {KEY}")
        self.assertNotIn(KEY, request.data.decode())
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], OPENROUTER_FREE_MODEL)
        self.assertEqual(payload["provider"]["max_price"], {"prompt": 0, "completion": 0, "request": 0})
        self.assertTrue(payload["provider"]["require_parameters"])
        self.assertEqual([tool["function"]["name"] for tool in payload["tools"]],
                         ["search_documentation", "analyze_code"])
        self.assertIn(FREE_MODEL, "\n".join(logs.output))

    def test_only_a_free_model_can_be_selected_explicitly(self):
        self.assertEqual(OpenRouterClient(KEY, FREE_MODEL).model, FREE_MODEL)
        with patch("model_api.urlopen") as send:
            with self.assertRaises(ModelAPIError):
                OpenRouterClient(KEY, "google/gemma-4-26b-a4b-it")
            with self.assertRaises(ModelAPIError):
                OpenRouterClient("gsk_test_placeholder")
        send.assert_not_called()

    def test_openrouter_quota_error_in_http_200_stops_the_turn(self):
        body = {"error": {"code": 429, "message": KEY}}
        with patch("model_api.urlopen", return_value=response(body)) as send:
            result = run_agent("Apa itu array?", OpenRouterClient(KEY).complete)

        self.assertEqual(result["status"], "quota_limit")
        self.assertEqual(send.call_count, 1)
        self.assertNotIn(KEY, result["answer"])

    def test_cli_can_check_openrouter_with_an_explicit_free_model(self):
        key_status = response({"data": {"is_free_tier": True}})
        reply = response({"model": FREE_MODEL, "choices": [{"message": {"content": "OK"}}]})
        output = io.StringIO()
        with patch.object(sys, "argv", ["main.py", "--check-api", "--provider", "openrouter", "--model", FREE_MODEL]):
            with patch("main.read_api_key", return_value=KEY) as read_key:
                with patch("model_api.urlopen", side_effect=[key_status, reply]) as send, redirect_stdout(output):
                    self.assertEqual(main.main(), 0)

        read_key.assert_called_once_with("OpenRouter", "OPENROUTER_API_KEY")
        self.assertEqual(send.call_args_list[0].args[0].full_url, "https://openrouter.ai/api/v1/key")
        self.assertEqual(json.loads(send.call_args.args[0].data)["model"], FREE_MODEL)
        self.assertIn(FREE_MODEL, output.getvalue())
        self.assertNotIn(KEY, output.getvalue())


if __name__ == "__main__":
    unittest.main()
