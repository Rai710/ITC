import io
import json
import unittest
from getpass import GetPassWarning
import warnings
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch

from gemini import GeminiClient, GeminiError
from main import read_gemini_key


class GeminiTests(unittest.TestCase):
    def test_key_is_only_used_in_the_authorization_header(self):
        placeholder = "test-key-placeholder"
        reply = {"role": "assistant", "content": "Jawaban."}
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"choices": [{"message": reply}]}).encode()
        with patch("model_api.urlopen", return_value=response) as send:
            result = GeminiClient(placeholder).complete([{"role": "user", "content": "Apa itu vector?"}])

        request = send.call_args.args[0]
        self.assertEqual(result, reply)
        self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        self.assertEqual(request.unredirected_hdrs["Authorization"], f"Bearer {placeholder}")
        self.assertNotIn(placeholder, request.data.decode())
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "gemini-4-hydrogen")
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual([tool["function"]["name"] for tool in payload["tools"]],
                         ["search_documentation", "analyze_code"])

    def test_quota_error_is_reported_without_reading_or_printing_raw_response(self):
        key = "test-key-placeholder"
        error = HTTPError("https://example.invalid", 429, "Rate limit", None, io.BytesIO(key.encode()))
        with patch("model_api.urlopen", side_effect=error) as send:
            with self.assertRaises(GeminiError) as raised:
                GeminiClient(key).complete([])

        self.assertEqual(raised.exception.status_code, 429)
        self.assertNotIn(key, str(raised.exception))
        self.assertEqual(send.call_count, 1)

    def test_model_access_uses_the_metadata_endpoint_without_sending_a_prompt(self):
        body = {"name": "models/gemini-4-hydrogen"}
        with patch("model_api.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as send:
            self.assertEqual(GeminiClient("dummy-key").check_model(), "gemini-4-hydrogen")

        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen")
        self.assertEqual(request.get_method(), "GET")
        self.assertIsNone(request.data)
        self.assertEqual(request.unredirected_hdrs["X-goog-api-key"], "dummy-key")

    def test_network_timeout_has_a_separate_error_message(self):
        with patch("model_api.urlopen", side_effect=TimeoutError()) as send:
            with self.assertRaises(GeminiError) as raised:
                GeminiClient("dummy-key").complete([])

        self.assertIn("waktu tunggu", str(raised.exception))
        self.assertEqual(send.call_args.kwargs["timeout"], 25)

    def test_key_can_be_entered_interactively_without_storing_it_in_environment(self):
        with patch.dict("os.environ", {}, clear=True) as environment:
            with patch("main.sys.stdin.isatty", return_value=True), patch("main.getpass", return_value=" dummy-key "):
                self.assertEqual(read_gemini_key(), "dummy-key")
            self.assertNotIn("GEMINI_API_KEY", environment)

    def test_unsafe_prompt_fallback_is_rejected(self):
        def unable_to_hide_input(_prompt):
            warnings.warn("Echo is on", GetPassWarning)

        with patch.dict("os.environ", {}, clear=True), patch("main.sys.stdin.isatty", return_value=True):
            with patch("main.getpass", side_effect=unable_to_hide_input):
                with self.assertRaises(GeminiError):
                    read_gemini_key()


if __name__ == "__main__":
    unittest.main()
