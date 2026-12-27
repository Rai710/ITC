"""Deskripsikan tool untuk model dan hubungkan panggilannya ke fungsi Python."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from analyzer import AnalysisResult, analyze_code
from rag import SearchHit, search_documentation


TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_documentation",
            "description": "Cari potongan dokumentasi C++ beserta sumbernya untuk menjawab atau menjelaskan aturan.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Pertanyaan atau topik C++."}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_code",
            "description": "Periksa kode C++17 dengan g++ dan ambil diagnostik compiler tanpa menjalankan program.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Kode C++ tanpa pagar Markdown."}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_MAP: dict[str, Callable[..., list[SearchHit] | AnalysisResult]] = {
    "search_documentation": search_documentation,
    "analyze_code": analyze_code,
}

REQUIRED_ARGUMENTS: dict[str, list[str]] = {
    schema["function"]["name"]: schema["function"]["parameters"]["required"]
    for schema in TOOL_SCHEMAS
}


class ToolResponse(TypedDict, total=False):
    result: list[SearchHit] | AnalysisResult
    error: str


def call_tool(name: str, arguments: str | dict[str, object], *, source_directory: Path | None = None) -> ToolResponse:
    """Validasi argumen JSON atau dict lalu panggil salah satu tool terdaftar."""
    tool = TOOL_MAP.get(name) if isinstance(name, str) else None
    if tool is None:
        return {"error": f"Tool {name!r} tidak terdaftar."}

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return {"error": f"Argumen untuk {name} berisi JSON tidak valid."}

    required = REQUIRED_ARGUMENTS[name]
    if not isinstance(arguments, dict) or set(arguments) != set(required):
        return {"error": f"Argumen untuk {name} harus berupa objek dengan kolom {', '.join(required)} saja."}

    # Kedua tool saat ini sama-sama menerima satu argumen teks.
    argument_name = required[0]
    value = arguments[argument_name]
    if not isinstance(value, str):
        return {"error": f"Argumen {argument_name!r} untuk {name} harus berupa teks."}

    try:
        if name == "analyze_code" and source_directory is not None:
            return {"result": tool(value, working_directory=source_directory)}
        return {"result": tool(value)}
    except (OSError, ValueError) as error:
        return {"error": f"Tool {name} gagal memproses data lokal ({type(error).__name__})."}
