import subprocess
import sys
import unittest
from pathlib import Path

from rag import read_chunks, search_documentation


PROJECT_DIR = Path(__file__).resolve().parent


class RagTests(unittest.TestCase):
    def test_document_produces_at_least_fourteen_topics_with_sources(self):
        chunks = read_chunks(PROJECT_DIR / "data" / "cpp_knowledge.txt")

        self.assertGreaterEqual(len(chunks), 14)
        for chunk in chunks:
            self.assertTrue(chunk["title"])
            self.assertTrue(chunk["text"])
            self.assertTrue(chunk["sources"])

    def test_cpp_questions_rank_the_relevant_topic_first(self):
        cases = {
            "Array gue cuma 9, kok posisi 10 bermasalah?": "Array dan std::vector",
            "Kenapa loop nggak berhenti?": "Perulangan for dan kondisi berhenti",
            "Kenapa perlu titik koma sebelum return?": "Kurung kurawal, titik koma, dan blok kode",
            "Kenapa while ini jadi infinite loop?": "Perulangan for dan kondisi berhenti",
            "Apa bedanya size dan capacity di vector?": "Array dan std::vector",
            "Kenapa getline kosong sesudah cin membaca angka?": "Input, output, dan std::string",
            "Kenapa muncul undefined reference pas linking?": "Header, namespace, dan linking",
            "Apa itu dangling pointer setelah objek lokal habis?": "Referensi, pointer, dan lifetime",
            "Bagaimana std::find memakai iterator end?": "Algoritma pustaka standar dan iterator",
        }
        for question, expected_title in cases.items():
            with self.subTest(question=question):
                results = search_documentation(question, top_k=2)
                self.assertEqual(results[0]["title"], expected_title)
                self.assertLessEqual(len(results), 2)
                self.assertGreater(results[0]["score"], 0)
                self.assertTrue(results[0]["sources"])

    def test_queries_without_matching_terms_return_no_results(self):
        self.assertEqual(search_documentation("Apa itu fotosintesis?"), [])
        self.assertEqual(search_documentation("   "), [])

    def test_main_works_from_outside_the_project_directory(self):
        result = subprocess.run(
            [sys.executable, "-B", str(PROJECT_DIR / "main.py"), "array dan vector"],
            cwd=PROJECT_DIR.parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        self.assertIn("Array dan std::vector", result.stdout)
        self.assertIn("skor", result.stdout)
        self.assertIn("https://learn.microsoft.com/", result.stdout)


if __name__ == "__main__":
    unittest.main()
