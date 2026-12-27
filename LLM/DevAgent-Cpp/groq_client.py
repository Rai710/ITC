"""Akses model GPT-OSS 20B dan tool lokal melalui GroqCloud."""

from model_api import ChatClient, ModelAPIError


GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_API_URL = "https://api.groq.com/openai/v1"


class GroqClient(ChatClient):
    name = "Groq"
    chat_url = f"{GROQ_API_URL}/chat/completions"
    completion_options = {"reasoning_effort": "low", "include_reasoning": False, "max_completion_tokens": 1600}

    def __init__(self, api_key: str):
        key = api_key.strip()
        if not key.startswith("gsk_") or len(key) == 4:
            raise ModelAPIError("Masukkan API key GroqCloud yang dibuat di console.groq.com/keys.")
        super().__init__(key, GROQ_MODEL)

    def check_model(self) -> str:
        models = self._request(f"{GROQ_API_URL}/models").get("data")
        if not isinstance(models, list):
            raise ModelAPIError("Groq tidak mengirim daftar model yang bisa dibaca.")
        for model in models:
            if isinstance(model, dict) and model.get("id") == self.model and model.get("active", True):
                return self.model
        raise ModelAPIError(f"Model {self.model} belum tersedia di akun Groq ini.")
