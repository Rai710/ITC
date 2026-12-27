"""Jalankan pencarian dokumentasi atau agent DevAgent dari terminal."""

import argparse
import logging
import os
import re
import sys
import warnings
from collections.abc import Callable
from getpass import GetPassWarning, getpass
from pathlib import Path

from agent import run_agent
from cpp_files import CPP_EXTENSIONS, file_question, pick_cpp_file
from gemini import GeminiClient
from groq_client import GroqClient
from model_api import ModelAPIError
from openrouter_client import OPENROUTER_FREE_MODEL, OpenRouterClient
from rag import search_documentation


FILE_COMMAND = re.compile(r"(?:tolong\s+)?(?:cek|buka)\s+file(?:\s+(.+))?", re.IGNORECASE)
FILE_READ_ERROR = "File C++ tidak bisa dibaca. Cek lokasinya dan pastikan file tersimpan sebagai UTF-8."


def show_results(query: str) -> None:
    results = search_documentation(query)
    if not results:
        print("Belum ada potongan yang cocok di dokumen C++.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\n{rank}. {result['title']} (skor {result['score']:.3f})")
        print(result["text"])
        print("\nSumber")
        for url in result["sources"]:
            print(f"  {url}")


def read_api_key(provider: str, variable: str) -> str:
    key = os.environ.get(variable, "").strip()
    if key:
        return key
    if not sys.stdin.isatty():
        raise ModelAPIError("Jalankan dari PowerShell interaktif untuk memasukkan API key secara tersembunyi.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            return getpass(f"{provider} API key (input disembunyikan): ").strip()
    except GetPassWarning:
        raise ModelAPIError("Terminal ini gagal menyembunyikan input key. Coba dari PowerShell langsung.") from None


def read_gemini_key() -> str:
    return read_api_key("Gemini", "GEMINI_API_KEY")


def prompt_loop(title: str, handle_question: Callable[[str], object], *, hint: str = "") -> int:
    print(title)
    if hint:
        print(hint)
    print("Tekan Enter pada pertanyaan kosong untuk keluar.")
    while True:
        try:
            question = input("\nTanya C++> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        handle_question(question)


def check_model_api(client: GeminiClient | GroqClient | OpenRouterClient) -> int:
    try:
        print(f"[1/2] Mengecek akses ke model {client.name}...", flush=True)
        model = client.check_model()
        print(f"[1/2] Pemeriksaan akses berhasil ({model}).", flush=True)
        print(f"[2/2] Meminta jawaban singkat dari {client.name}...", flush=True)
        reply = client.complete([{"role": "user", "content": "Balas dengan satu kata: OK."}])
        answer = reply.get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise ModelAPIError(f"{client.name} merespons tanpa teks jawaban.")
    except ModelAPIError as error:
        print(f"Cek API gagal. {error}", file=sys.stderr, flush=True)
        return 1

    print(f"[2/2] {client.name} berhasil mengirim teks jawaban.")
    return 0


def run_model_cli(question: str, source_file: Path | None, *, provider: str, model: str | None = None,
                  check_api: bool = False) -> int:
    if source_file is not None:
        try:
            question = file_question(source_file, question)
        except (OSError, UnicodeError):
            print(FILE_READ_ERROR, file=sys.stderr)
            return 2

    try:
        if provider == "groq":
            client = GroqClient(read_api_key("Groq", "GROQ_API_KEY"))
        elif provider == "openrouter":
            client = OpenRouterClient(read_api_key("OpenRouter", "OPENROUTER_API_KEY"),
                                      model or OPENROUTER_FREE_MODEL)
        else:
            client = GeminiClient(read_gemini_key())
    except ModelAPIError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        print("Input key dibatalkan.", file=sys.stderr)
        return 2

    if check_api:
        return check_model_api(client)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    history: list[dict] = []

    def submit(text: str, source: Path | None = None) -> int:
        if source is not None:
            print(f"Membuka {source.name} untuk diperiksa.", flush=True)
        directory = source.resolve().parent if source is not None else None
        result = run_agent(text, client.complete, history=history, source_directory=directory)
        print(result["answer"])
        return 0 if result["status"] == "answered" else 1

    def answer_with_agent(text: str) -> int:
        request = FILE_COMMAND.fullmatch(text.strip())
        if request is None:
            return submit(text)

        location = request[1]
        if location:
            if location.startswith(('"', "'")) and location.endswith(location[0]):
                location = location[1:-1]
            source = Path(location)
        else:
            try:
                source = pick_cpp_file()
            except OSError:
                print('Pemilih file tidak tersedia. Ketik "cek file" diikuti lokasi file C++.')
                return 2
            if source is None:
                print("Pemilihan file dibatalkan.")
                return 0

        if source.suffix.lower() not in CPP_EXTENSIONS:
            print("Pilih file C++ dengan akhiran .cpp, .cc, .cxx, atau .c++.")
            return 2
        try:
            text = file_question(source)
        except (OSError, UnicodeError):
            print(FILE_READ_ERROR, file=sys.stderr)
            return 2
        return submit(text, source)

    if source_file is not None:
        return submit(question, source_file)
    if question:
        return answer_with_agent(question)
    return prompt_loop(
        f"DevAgent | {client.name} | {client.model}",
        answer_with_agent,
        hint='Ketik "cek file" untuk memilih file C++.',
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Cari materi C++ secara lokal atau gunakan agent AI.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent", action="store_true", help="aktifkan agent AI")
    mode.add_argument("--check-api", action="store_true", help="cek akses dan respons model")
    parser.add_argument("--provider", choices=("gemini", "groq", "openrouter"), default="gemini",
                        help="provider agent atau tes API (bawaan: gemini)")
    parser.add_argument("--model", help="pilih ID :free tertentu pada OpenRouter")
    parser.add_argument("--file", type=Path, help="lampirkan file C++ UTF-8 ke pertanyaan agent")
    parser.add_argument("question", nargs="*", help="pertanyaan C++; kosongkan untuk mode interaktif")
    args = parser.parse_args()
    question = " ".join(args.question)
    if args.model is not None and args.provider != "openrouter":
        parser.error("--model perlu digunakan bersama --provider openrouter.")
    if args.agent:
        return run_model_cli(question, args.file, provider=args.provider, model=args.model)
    if args.check_api:
        if args.file is not None or question:
            parser.error("--check-api dijalankan tanpa pertanyaan atau file.")
        return run_model_cli("", None, provider=args.provider, model=args.model, check_api=True)
    if args.file is not None:
        parser.error("--file perlu digunakan bersama --agent.")
    if question:
        show_results(question)
        return 0
    return prompt_loop("DevAgent | Pencarian dokumentasi C++", show_results)


if __name__ == "__main__":
    sys.exit(main())
