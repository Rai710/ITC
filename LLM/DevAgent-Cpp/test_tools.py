import json
import shutil
import unittest
from unittest.mock import Mock, patch

from tools import TOOL_MAP, TOOL_SCHEMAS, call_tool


class ToolTests(unittest.TestCase):
    def test_schema_names_match_the_registered_tools(self):
        required_arguments = {
            schema["function"]["name"]: schema["function"]["parameters"]["required"]
            for schema in TOOL_SCHEMAS
        }

        self.assertEqual(required_arguments, {"search_documentation": ["query"], "analyze_code": ["code"]})
        self.assertEqual(set(TOOL_MAP), set(required_arguments))

    def test_search_accepts_a_dict_or_model_style_json(self):
        arguments = {"query": "Apa beda array dan std::vector?"}
        for payload in (arguments, json.dumps(arguments)):
            with self.subTest(payload=payload):
                response = call_tool("search_documentation", payload)

                self.assertEqual(response["result"][0]["title"], "Array dan std::vector")

    @unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk tes analyzer")
    def test_analyzer_returns_a_compiler_error_as_a_tool_result(self):
        arguments = json.dumps({"code": "int main() {\n    int nilai = 90\n    return nilai;\n}\n"})

        response = call_tool("analyze_code", arguments)

        self.assertEqual(response["result"]["status"], "compile_error")
        self.assertEqual(response["result"]["diagnostics"][0]["line"], 3)

    def test_invalid_calls_are_rejected_before_the_tool_runs(self):
        cases = [
            ("__import__", {"query": "os"}, "tidak terdaftar"),
            ("search_documentation", "{", "JSON tidak valid"),
            ("search_documentation", "[]", "objek"),
            ("search_documentation", {}, "query"),
            ("search_documentation", {"query": "vector", "top_k": 5}, "query"),
            ("analyze_code", {"code": 42}, "teks"),
        ]
        search = Mock()
        analyzer = Mock()
        with patch.dict(TOOL_MAP, search_documentation=search, analyze_code=analyzer):
            for name, arguments, message in cases:
                with self.subTest(name=name, arguments=arguments):
                    response = call_tool(name, arguments)

                    self.assertIn(message, response["error"])

        search.assert_not_called()
        analyzer.assert_not_called()

    def test_document_read_failure_is_reported_to_the_caller(self):
        failure = Mock(side_effect=FileNotFoundError())

        with patch.dict(TOOL_MAP, search_documentation=failure):
            response = call_tool("search_documentation", {"query": "array"})

        self.assertIn("search_documentation", response["error"])


if __name__ == "__main__":
    unittest.main()
