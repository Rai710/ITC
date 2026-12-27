import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyzer import analyze_code


PROJECT_DIR = Path(__file__).resolve().parent


@unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk tes compiler")
class CompilerTests(unittest.TestCase):
    def test_valid_source_passes_without_running_main(self):
        result = analyze_code("int main() { return 42; }\n")

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["diagnostics"], [])

    def test_missing_semicolon_returns_compiler_location(self):
        source = "int main() {\n    int nilai = 90\n    return nilai;\n}\n"

        result = analyze_code(source)

        self.assertEqual(result["status"], "compile_error")
        first_error = result["diagnostics"][0]
        self.assertEqual(first_error["severity"], "error")
        self.assertEqual(first_error["line"], 3)
        self.assertIsInstance(first_error["column"], int)
        self.assertIn("';'", first_error["message"])

    def test_syntax_check_can_pass_code_with_out_of_bounds_access(self):
        result = analyze_code("int main() { int data[9]{}; return data[9]; }\n")

        self.assertEqual(result["status"], "passed")

    def test_cli_resolves_quoted_header_next_to_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "example.cpp"
            (source.parent / "value.hpp").write_text("constexpr int value = 42;\n", encoding="utf-8")
            source.write_text('#include "value.hpp"\nint main() { return value; }\n', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(PROJECT_DIR / "analyzer.py"), str(source)],
                cwd=PROJECT_DIR,
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )

        self.assertIn("Pemeriksaan C++17 lolos", result.stdout)


class AnalyzerFailureTests(unittest.TestCase):
    def test_compiler_does_not_inherit_model_keys(self):
        process = subprocess.CompletedProcess("g++", 0, stderr="")
        keys = {"GEMINI_API_KEY": "dummy-key", "GROQ_API_KEY": "gsk_test_placeholder",
                "OPENROUTER_API_KEY": "dummy-openrouter"}
        with patch.dict("os.environ", keys):
            with patch("analyzer.subprocess.run", return_value=process) as compiler:
                analyze_code("int main() {}\n")

        self.assertTrue(set(keys).isdisjoint(compiler.call_args.kwargs["env"]))

    def test_unavailable_or_slow_compiler_returns_tool_error(self):
        cases = [
            (FileNotFoundError(), "tidak ditemukan"),
            (subprocess.TimeoutExpired("g++", 10), "melebihi"),
        ]
        for failure, expected_message in cases:
            with self.subTest(failure=type(failure).__name__):
                with patch("analyzer.subprocess.run", side_effect=failure):
                    result = analyze_code("int main() {}\n")

                self.assertEqual(result["status"], "tool_error")
                self.assertEqual(result["diagnostics"], [])
                self.assertIn(expected_message, result["output"])


if __name__ == "__main__":
    unittest.main()
