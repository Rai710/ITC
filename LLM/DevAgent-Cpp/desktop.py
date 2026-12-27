"""Jendela lokal untuk memilih dan memeriksa file C++."""

import os
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from tkinter import simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from agent import run_agent
from analyzer import check_source
from cpp_files import CPP_EXTENSIONS, EXAMPLE_DIR, file_question, pick_cpp_file
from gemini import GeminiClient


class DevAgentWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.source: Path | None = None
        self.client: GeminiClient | None = None
        self.filename = tk.StringVar(root, value="Belum ada file dipilih")
        self.status = tk.StringVar(root, value="Hasil pemeriksaan")

        root.title("DevAgent")
        root.geometry("760x480")
        root.minsize(510, 340)

        content = ttk.Frame(root, padding=24)
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="Cek file C++", font=("Segoe UI", 24, "bold")).pack(anchor="w")
        ttk.Label(content, text="Pilih file dan DevAgent langsung memeriksa sintaksnya.").pack(anchor="w", pady=(4, 16))

        actions = ttk.Frame(content)
        actions.pack(fill="x")
        ttk.Style(root).configure("FileAction.TButton", padding=(12, 7), font=("Segoe UI", 10))
        self.choose_button = ttk.Button(actions, text="Pilih file C++", style="FileAction.TButton", command=self.choose_file)
        self.choose_button.pack(side="left")
        self.explain_button = ttk.Button(actions, text="Jelaskan dengan Gemini", style="FileAction.TButton",
                                         command=self.explain_file)
        self.explain_button.pack(side="left", padx=(10, 0))
        self.explain_button.state(["disabled"])

        ttk.Label(content, textvariable=self.filename).pack(anchor="w", pady=(10, 18))
        ttk.Label(content, textvariable=self.status, font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 5))
        self.output = ScrolledText(content, wrap="word", font="TkFixedFont", padx=12, pady=10, height=7)
        self.output.pack(fill="both", expand=True)
        self.show_output("Hasil akan muncul setelah file dipilih.")
        ttk.Label(content, text="Cek sintaks berjalan di laptop. Penjelasan Gemini mengirim isi file ke Google.").pack(
            anchor="w", pady=(10, 0),
        )
        self.choose_button.focus_set()

    def show_output(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def choose_file(self) -> None:
        try:
            source = pick_cpp_file(parent=self.root, initial_dir=self.source.parent if self.source else EXAMPLE_DIR)
        except OSError as error:
            self.status.set("Pemilih file gagal")
            self.show_output(str(error))
            return
        if source is None:
            return
        if source.suffix.lower() not in CPP_EXTENSIONS:
            self.source = None
            self.filename.set("Belum ada file dipilih")
            self.explain_button.state(["disabled"])
            self.status.set("Pilih file C++")
            self.show_output("Pilih file dengan akhiran .cpp, .cc, .cxx, atau .c++.")
            return

        self.source = source
        self.filename.set(source.name)
        self.output.configure(font="TkFixedFont")
        self.show_output("Sedang memeriksa file...")

        def analyze() -> tuple[str, str]:
            result = check_source(str(source.resolve()))
            labels = {
                "passed": "Pemeriksaan sintaks lolos",
                "compile_error": "Compiler menemukan masalah",
                "tool_error": "Pemeriksaan gagal",
            }
            return labels[result["status"]], result["output"] or "Sintaks C++17 lolos pemeriksaan."

        self.start_task("Memeriksa sintaks...", analyze)

    def explain_file(self) -> None:
        source = self.source
        if source is None:
            return
        client = self.client
        if client is None:
            key = os.environ.get("GEMINI_API_KEY", "").strip() or simpledialog.askstring(
                "API key Gemini", "Masukkan API key dari Google AI Studio.", parent=self.root, show="*",
            )
            if not key or not key.strip():
                return
            client = self.client = GeminiClient(key)

        def explain() -> tuple[str, str]:
            try:
                question = file_question(source)
            except (OSError, UnicodeError):
                return "File tidak bisa dibaca", "Coba pilih ulang file C++ yang tersimpan sebagai UTF-8."
            result = run_agent(question, client.complete, source_directory=source.resolve().parent)
            label = "Penjelasan Gemini" if result["status"] == "answered" else "Penjelasan Gemini gagal"
            return label, result["answer"]

        self.output.configure(font="TkDefaultFont")
        self.start_task("Menunggu penjelasan Gemini...", explain)

    def start_task(self, waiting: str, work: Callable[[], tuple[str, str]]) -> None:
        self.status.set(waiting)
        self.choose_button.state(["disabled"])
        self.explain_button.state(["disabled"])
        results: Queue[tuple[str, str]] = Queue(maxsize=1)

        def perform() -> None:
            try:
                results.put(work())
            except Exception:
                results.put(("Proses terhenti", "Coba pilih kembali file C++ yang mau diperiksa."))

        def poll() -> None:
            try:
                status, text = results.get_nowait()
            except Empty:
                self.root.after(50, poll)
                return
            self.status.set(status)
            self.show_output(text)
            self.choose_button.state(["!disabled"])
            self.explain_button.state(["!disabled"])

        Thread(target=perform, daemon=True).start()
        self.root.after(50, poll)


def main() -> None:
    root = tk.Tk()
    DevAgentWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
