import copy
import json
import shutil
import unittest
from unittest.mock import call, patch

from agent import MAX_STEPS, run_agent
from gemini import GeminiError


VALID_CODE = "int main() { return 0; }"
INVALID_CODE = "int main() {\n    int nilai = 90\n    return nilai;\n}\n"
FIXED_CODE = INVALID_CODE.replace("90\n", "90;\n")


def tool_reply(name, arguments, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def __call__(self, messages):
        self.requests.append(copy.deepcopy(messages))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class AgentTests(unittest.TestCase):
    def test_simple_greetings_get_a_local_answer_without_a_model_request(self):
        model = ScriptedModel()
        for greeting in ("hai", "Halo!", " selamat pagi "):
            with self.subTest(greeting=greeting):
                result = run_agent(greeting, model)

                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["steps"], 0)
                self.assertIn("DevAgent", result["answer"])
        self.assertEqual(model.requests, [])

    def test_rag_only(self):
        first = tool_reply("search_documentation", {"query": "Apa beda array dan std::vector?"}, "call_search")
        model = ScriptedModel(first, {"role": "assistant", "content": "Vector dapat bertambah ukurannya."})
        with self.assertLogs("devagent", level="INFO") as trace:
            result = run_agent("Hai, apa beda array dan std::vector?", model)

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["steps"], 2)
        tool_message = model.requests[1][-1]
        self.assertEqual(tool_message["tool_call_id"], "call_search")
        self.assertEqual(json.loads(tool_message["content"])["result"][0]["title"], "Array dan std::vector")
        self.assertIn("search_documentation", "\n".join(trace.output))

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk tes analyzer")
    def test_analyzer_only(self):
        model = ScriptedModel(
            tool_reply("analyze_code", {"code": VALID_CODE}, "call_analyze"),
            {"role": "assistant", "content": "Pemeriksaan sintaks lolos."},
        )

        result = run_agent("Cek sintaks saja. " + VALID_CODE, model)

        self.assertEqual(result["steps"], 2)
        self.assertEqual(json.loads(model.requests[1][-1]["content"])["result"]["status"], "passed")

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk tes gabungan")
    def test_analyzer_then_rag(self):
        analyze = tool_reply("analyze_code", {"code": INVALID_CODE}, "call_analyze")
        analyze["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "dummy-signature"}}
        model = ScriptedModel(
            analyze,
            tool_reply("search_documentation", {"query": "C++ titik koma sebelum return"}, "call_search"),
            {"role": "assistant", "content": "Tambahkan titik koma pada deklarasi."},
        )

        result = run_agent("Cek dan jelaskan error. " + INVALID_CODE, model)

        self.assertEqual(result["steps"], 3)
        self.assertEqual(model.requests[1][-2]["tool_calls"], analyze["tool_calls"])
        observations = [message for message in model.requests[2] if message["role"] == "tool"]
        self.assertEqual([obs["tool_call_id"] for obs in observations], ["call_analyze", "call_search"])
        self.assertEqual(json.loads(observations[0]["content"])["result"]["diagnostics"][0]["line"], 3)
        self.assertEqual(json.loads(observations[1]["content"])["result"][0]["title"],
                         "Kurung kurawal, titik koma, dan blok kode")

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk tes validasi ulang")
    def test_agent_can_recheck_the_proposed_fix(self):
        model = ScriptedModel(
            tool_reply("analyze_code", {"code": INVALID_CODE}, "call_analyze"),
            tool_reply("search_documentation", {"query": "titik koma sebelum return"}, "call_search"),
            tool_reply("analyze_code", {"code": FIXED_CODE}, "call_recheck"),
            {"role": "assistant", "content": "Saran perbaikan lolos pemeriksaan."},
        )

        result = run_agent("Perbaiki dan validasi ulang. " + INVALID_CODE, model)

        self.assertEqual(result["steps"], 4)
        self.assertEqual(json.loads(model.requests[-1][-1]["content"])["result"]["status"], "passed")

    def test_loop_stops_after_five_model_requests(self):
        model = ScriptedModel(*(tool_reply("search_documentation", {"query": "array"}, f"call_{i}")
                                for i in range(MAX_STEPS)))

        result = run_agent("Cari dokumentasi array", model)

        self.assertEqual(result["status"], "step_limit")
        self.assertEqual(result["steps"], 5)
        self.assertEqual(len(model.requests), 5)

    def test_temporary_503_retries_the_same_messages_then_answers(self):
        model = ScriptedModel(
            GeminiError("Gemini sementara tidak tersedia.", status_code=503),
            {"role": "assistant", "content": "Saya DevAgent, asisten C++."},
        )
        with patch("time.sleep") as wait:
            result = run_agent("Kamu siapa?", model)

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(model.requests[0], model.requests[1])
        wait.assert_called_once_with(1)

    def test_persistent_503_stops_after_two_retries(self):
        unavailable = GeminiError("Gemini sementara tidak tersedia.", status_code=503)
        model = ScriptedModel(unavailable, unavailable, unavailable)
        with patch("time.sleep") as wait:
            result = run_agent("Kamu siapa?", model)

        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["steps"], 3)
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(wait.call_args_list, [call(1), call(2)])

    def test_503_on_last_step_does_not_exceed_the_request_limit(self):
        tools = [tool_reply("search_documentation", {"query": "array"}, f"call_{i}")
                 for i in range(MAX_STEPS - 1)]
        model = ScriptedModel(*tools, GeminiError("Gemini sementara tidak tersedia.", status_code=503))
        with patch("time.sleep") as wait:
            result = run_agent("Jelaskan array", model)

        self.assertEqual(result["steps"], 5)
        self.assertEqual(len(model.requests), 5)
        wait.assert_not_called()

    def test_quota_error_stops_without_retry_and_preserves_previous_turn(self):
        history = []
        first = ScriptedModel({"role": "assistant", "content": "Jawaban pertama."})
        run_agent("Pertanyaan pertama", first, history=history)
        second = ScriptedModel(GeminiError("Kuota Gemini tercapai.", status_code=429))

        result = run_agent("Pertanyaan kedua", second, history=history)

        self.assertEqual(result["status"], "quota_limit")
        self.assertEqual(len(second.requests), 1)
        self.assertEqual(second.requests[0][1:3], history)
        self.assertEqual([message["content"] for message in history], ["Pertanyaan pertama", "Jawaban pertama."])

    def test_rejected_tool_call_is_returned_to_the_model_with_its_id(self):
        model = ScriptedModel(
            tool_reply("search_documentation", {"query": 9}, "call_invalid"),
            {"role": "assistant", "content": "Kueri harus berupa teks."},
        )

        result = run_agent("Cari tentang array", model)

        self.assertEqual(result["status"], "answered")
        observation = model.requests[1][-1]
        self.assertEqual(observation["tool_call_id"], "call_invalid")
        self.assertIn("harus berupa teks", json.loads(observation["content"])["error"])


if __name__ == "__main__":
    unittest.main()
