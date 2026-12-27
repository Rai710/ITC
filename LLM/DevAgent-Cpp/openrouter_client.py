"""Akses model OpenRouter dengan batas harga nol."""

import logging
import re

from model_api import ChatClient, ModelAPIError


OPENROUTER_API_URL = "https://openrouter.ai/api/v1"
OPENROUTER_FREE_MODEL = "openrouter/free"
FREE_MODEL_ID = re.compile(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+:free")
LOG = logging.getLogger("devagent")


class OpenRouterClient(ChatClient):
    name = "OpenRouter"
    chat_url = f"{OPENROUTER_API_URL}/chat/completions"
    completion_options = {
        "provider": {
            "allow_fallbacks": True,
            "require_parameters": True,
            "max_price": {"prompt": 0, "completion": 0, "request": 0},
        },
    }

    def __init__(self, api_key: str, model: str = OPENROUTER_FREE_MODEL):
        if model != OPENROUTER_FREE_MODEL and not FREE_MODEL_ID.fullmatch(model):
            raise ModelAPIError("Pakai openrouter/free atau ID model OpenRouter yang berakhiran :free.")
        key = api_key.strip()
        if not key.startswith("sk-or-") or len(key) == 6:
            raise ModelAPIError("Masukkan API key OpenRouter yang dibuat di openrouter.ai/keys.")
        super().__init__(key, model)

    def check_model(self) -> str:
        # /key mengecek kredensial. Ketersediaan model dicek lewat chat completion berikutnya.
        credentials = self._request(f"{OPENROUTER_API_URL}/key").get("data")
        if not isinstance(credentials, dict):
            raise ModelAPIError("OpenRouter tidak mengirim status key yang bisa dibaca.")
        return self.model

    def _request(self, url: str, payload: dict | None = None, *, key_header: str = "Authorization") -> dict:
        result = super()._request(url, payload, key_header=key_header)
        error = result.get("error")
        if isinstance(error, dict):
            status = error.get("code")
            if status == 429:
                raise ModelAPIError("Batas permintaan OpenRouter tercapai (HTTP 429). Coba lagi nanti.", status_code=429)
            status = status if type(status) is int and 400 <= status < 600 else None
            code = f" (HTTP {status})" if status is not None else ""
            raise ModelAPIError(f"OpenRouter tidak dapat menyelesaikan permintaan{code}.", status_code=status)

        model = result.get("model")
        if url == self.chat_url and isinstance(model, str):
            LOG.info("OpenRouter | model yang dipakai %s", model)
        return result
