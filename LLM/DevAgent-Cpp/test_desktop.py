import shutil
import unittest
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError as error:
    raise unittest.SkipTest("Tkinter diperlukan untuk menguji jendela DevAgent") from error

from desktop import DevAgentWindow


EXAMPLES = Path(__file__).resolve().parent / "cpp"


@unittest.skipUnless(shutil.which("g++"), "g++ diperlukan untuk menguji pemilih file")
class DesktopTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app = DevAgentWindow(self.root)

    def wait_for_result(self):
        deadline = monotonic() + 12
        while self.app.choose_button.instate(["disabled"]) and monotonic() < deadline:
            self.root.update()
            sleep(0.01)
        self.assertFalse(self.app.choose_button.instate(["disabled"]))

    def choose_example(self, name):
        with patch("tkinter.filedialog.askopenfilename", return_value=str(EXAMPLES / name)):
            self.app.choose_button.invoke()
        self.wait_for_result()

    def test_file_picker_runs_the_local_analyzer_for_valid_and_invalid_files(self):
        with patch("desktop.GeminiClient") as client:
            self.choose_example("contoh_valid.cpp")
            self.assertEqual(self.app.status.get(), "Pemeriksaan sintaks lolos")
            self.choose_example("kurang_titik_koma.cpp")

        self.assertEqual(self.app.filename.get(), "kurang_titik_koma.cpp")
        self.assertEqual(self.app.status.get(), "Compiler menemukan masalah")
        self.assertIn("expected", self.app.output.get("1.0", "end"))
        client.assert_not_called()

    def test_cancelling_the_picker_preserves_the_displayed_result(self):
        self.choose_example("contoh_valid.cpp")
        with patch("tkinter.filedialog.askopenfilename", return_value=""):
            self.app.choose_button.invoke()

        self.assertEqual(self.app.filename.get(), "contoh_valid.cpp")
        self.assertEqual(self.app.status.get(), "Pemeriksaan sintaks lolos")

    def test_gemini_explanation_is_optional_and_uses_the_selected_file(self):
        self.choose_example("kurang_titik_koma.cpp")
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            with patch("desktop.simpledialog.askstring", return_value="dummy-key") as ask_key:
                with patch("desktop.run_agent", return_value={"status": "answered", "answer": "Tambahkan titik koma."}) as agent:
                    self.app.explain_button.invoke()
                    self.wait_for_result()

        self.assertEqual(ask_key.call_args.kwargs["show"], "*")
        self.assertIn("int nilai = 90", agent.call_args.args[0])
        self.assertEqual(self.app.status.get(), "Penjelasan Gemini")
        self.assertIn("Tambahkan titik koma.", self.app.output.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
