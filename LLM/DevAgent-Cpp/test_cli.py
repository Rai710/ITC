import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main
from test_agent import ScriptedModel, tool_reply


EXAMPLE = Path(__file__).resolve().parent / "cpp" / "kurang_titik_koma.cpp"


class AgentCliTests(unittest.TestCase):
    def run_session(self, replies, inputs, selected_file=None):
        model = ScriptedModel(*replies)
        output = io.StringIO()
        with patch.object(sys, "argv", ["main.py", "--agent"]):
            with patch("main.read_gemini_key", return_value="test-key"), patch("main.GeminiClient") as client:
                client.return_value.complete = model
                with patch("builtins.input", side_effect=inputs), patch("main.pick_cpp_file", return_value=selected_file):
                    with redirect_stdout(output), redirect_stderr(output):
                        self.assertEqual(main.main(), 0)
        return model.requests, output.getvalue()

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk menguji file C++")
    def test_opening_a_file_uses_the_real_compiler_inside_agent(self):
        code = EXAMPLE.read_text(encoding="utf-8")
        requests, output = self.run_session([
            tool_reply("analyze_code", {"code": code}, "call_analysis"),
            tool_reply("search_documentation", {"query": "C++ titik koma deklarasi"}, "call_docs"),
            {"role": "assistant", "content": "Tambahkan titik koma."},
        ], ["cek file", ""], selected_file=EXAMPLE)

        self.assertIn(code, requests[0][-1]["content"])
        self.assertEqual(json.loads(requests[1][-1]["content"])["result"]["status"], "compile_error")
        self.assertIn("Tambahkan titik koma.", output)
        self.assertIn(EXAMPLE.name, output)

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk menguji header lokal")
    def test_quoted_path_preserves_the_directory_of_local_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "file dengan spasi.cpp"
            code = '#include "value.hpp"\nint main() { return value; }\n'
            source.write_text(code, encoding="utf-8")
            source.with_name("value.hpp").write_text("constexpr int value = 0;\n", encoding="utf-8")
            requests, _ = self.run_session([
                tool_reply("analyze_code", {"code": code}, "call_analysis"),
                {"role": "assistant", "content": "Lolos."},
            ], [f'buka file "{source}"', ""])

        self.assertEqual(json.loads(requests[1][-1]["content"])["result"]["status"], "passed")

    def test_cancelled_or_missing_file_does_not_send_data_to_gemini(self):
        requests, output = self.run_session(
            [{"role": "assistant", "content": "Array menyimpan elemen."}],
            ["cek file", "cek file ./cpp/tidak-ada.cpp", "Apa itu array?", ""],
        )
        self.assertIn("Pemilihan file dibatalkan", output)
        self.assertIn("File C++ tidak bisa dibaca", output)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][-1]["content"], "Apa itu array?")


if __name__ == "__main__":
    unittest.main()
