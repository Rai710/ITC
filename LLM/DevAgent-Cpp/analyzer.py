"""Periksa kode C++ dengan g++ tanpa menjalankan program pengguna."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal, TypedDict


TIMEOUT_SECONDS = 10
DIAGNOSTIC_LINE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?:(?P<column>\d+):)? "
    r"(?P<severity>fatal error|error|warning|note): (?P<message>.*)$"
)


class Diagnostic(TypedDict):
    file: str
    line: int
    column: int | None
    severity: str
    message: str


class AnalysisResult(TypedDict):
    status: Literal["passed", "compile_error", "tool_error"]
    diagnostics: list[Diagnostic]
    output: str


def parse_diagnostics(output: str) -> list[Diagnostic]:
    """Pisahkan lokasi dan pesan dari baris diagnostik g++."""
    diagnostics: list[Diagnostic] = []
    for line in output.splitlines():
        match = DIAGNOSTIC_LINE.match(line)
        if match is None:
            continue
        column = match["column"]
        diagnostics.append({
            "file": match["file"],
            "line": int(match["line"]),
            "column": int(column) if column else None,
            "severity": match["severity"],
            "message": match["message"],
        })
    return diagnostics


def tool_error(message: str) -> AnalysisResult:
    return {"status": "tool_error", "diagnostics": [], "output": message}


def check_source(source: str, code: str | None = None, *, working_directory: Path | None = None) -> AnalysisResult:
    command = ["g++", "-std=c++17", "-fsyntax-only", "-fdiagnostics-color=never", "-x", "c++", source]
    environment = os.environ.copy()
    for key_name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        environment.pop(key_name, None)
    environment["LC_ALL"] = "C"
    try:
        process = subprocess.run(
            command,
            input=code,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=environment,
            cwd=working_directory,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError:
        return tool_error("Compiler g++ tidak ditemukan di PATH.")
    except subprocess.TimeoutExpired:
        return tool_error(f"Pemeriksaan g++ melebihi {TIMEOUT_SECONDS} detik.")
    except OSError as error:
        return tool_error(f"Compiler g++ gagal dijalankan. {error}")

    output = process.stderr.strip()
    if process.returncode and not output:
        output = f"Compiler g++ berhenti dengan kode {process.returncode}."
    return {
        "status": "passed" if process.returncode == 0 else "compile_error",
        "diagnostics": parse_diagnostics(output),
        "output": output,
    }


def analyze_code(code: str, *, working_directory: Path | None = None) -> AnalysisResult:
    """Periksa kode C++ yang dikirim sebagai teks dan kembalikan hasilnya."""
    return check_source("-", code, working_directory=working_directory)


def main() -> int:
    parser = argparse.ArgumentParser(description="Periksa sintaks C++17 dengan g++.")
    parser.add_argument("source", help="path file C++ atau - untuk membaca dari terminal")
    args = parser.parse_args()
    if args.source == "-":
        result = analyze_code(sys.stdin.read())
    else:
        # Berikan path asli ke g++ agar header lokal dicari relatif ke file C++.
        result = check_source(str(Path(args.source).resolve()))

    if result["output"]:
        print(result["output"])
    if result["status"] == "passed":
        print("Pemeriksaan C++17 lolos.")
        return 0
    return 1 if result["status"] == "compile_error" else 2


if __name__ == "__main__":
    sys.exit(main())
