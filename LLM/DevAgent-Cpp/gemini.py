"""Hubungi Gemini melalui Chat Completions dengan pustaka standar Python."""

from urllib.parse import quote

from model_api import ChatClient, ModelAPIError as GeminiError


GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiClient(ChatClient):
    name = "Gemini"
    chat_url = f"{GEMINI_API_URL}/openai/chat/completions"
    completion_options = {"reasoning_effort": "low"}

    def __init__(self, api_key: str, model: str = GEMINI_MODEL):
        key = api_key.strip()
        if key.startswith("gsk_"):
            raise GeminiError("Ini key GroqCloud. Gunakan --provider groq untuk memakainya.")
        if key.startswith("sk-or-"):
            raise GeminiError("Ini key OpenRouter. Gunakan --provider openrouter untuk memakainya.")
        super().__init__(key, model)

    def check_model(self) -> str:
        metadata = self._request(f"{GEMINI_API_URL}/models/{quote(self.model, safe='')}", key_header="X-Goog-Api-Key")
        model = metadata.get("name")
        if not isinstance(model, str) or not model.startswith("models/"):
            raise GeminiError("Gemini tidak mengirim ID model yang dapat dibaca.")
        return model.removeprefix("models/")
