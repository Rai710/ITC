"""Kirim permintaan Chat Completions dan laporkan error tanpa mencetak key."""

import json
from http.client import HTTPException
from socket import gaierror
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tools import TOOL_SCHEMAS


REQUEST_TIMEOUT = 25


class ModelAPIError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ChatClient:
    name: str
    chat_url: str
    completion_options: dict

    def __init__(self, api_key: str, model: str):
        self._api_key = api_key.strip()
        self.model = model
        if not self._api_key:
            raise ModelAPIError(f"API key {self.name} masih kosong.")

    def complete(self, messages: list[dict]) -> dict:
        completion = self._request(self.chat_url, {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            **self.completion_options,
        })
        try:
            message = completion["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ModelAPIError(f"{self.name} tidak mengirim pesan jawaban yang dapat dipakai.") from None
        if not isinstance(message, dict):
            raise ModelAPIError(f"Format pesan jawaban {self.name} tidak valid.")
        return message

    def _request(self, url: str, payload: dict | None = None, *, key_header: str = "Authorization") -> dict:
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        value = f"Bearer {self._api_key}" if key_header == "Authorization" else self._api_key
        request.add_unredirected_header(key_header, value)

        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                document = json.loads(response.read())
        except HTTPError as error:
            error.close()
            if error.code == 429:
                message = f"Kuota atau batas permintaan {self.name} tercapai (HTTP 429). Cek kuota akun dan coba lagi nanti."
            elif error.code == 503:
                message = f"Layanan {self.name} sementara tidak tersedia (HTTP 503). Coba lagi nanti."
            elif error.code in (401, 403):
                message = f"Akses {self.name} ditolak (HTTP {error.code}). Cek key dan izin akun."
            elif error.code == 400:
                message = f"{self.name} menolak permintaan (HTTP 400). Cek key dan akses model."
            elif error.code == 404:
                message = f"Model {self.name} tidak tersedia untuk akun ini (HTTP 404)."
            else:
                message = f"{self.name} gagal memproses permintaan (HTTP {error.code})."
            raise ModelAPIError(message, status_code=error.code) from None
        except (OSError, HTTPException) as error:
            reason = error.reason if isinstance(error, URLError) else error
            if isinstance(reason, TimeoutError):
                raise ModelAPIError(f"{self.name} melewati batas waktu tunggu jaringan ({REQUEST_TIMEOUT} detik).") from None
            if isinstance(reason, gaierror):
                raise ModelAPIError(f"Nama server {self.name} tidak bisa ditemukan lewat DNS.") from None
            raise ModelAPIError(f"Koneksi ke server {self.name} gagal.") from None
        except (ValueError, RecursionError):
            raise ModelAPIError(f"{self.name} mengirim data yang tidak bisa dibaca.") from None

        if not isinstance(document, dict):
            raise ModelAPIError(f"Format respons {self.name} tidak valid.")
        return document
