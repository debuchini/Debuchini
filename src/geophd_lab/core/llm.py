import httpx
import json
import logging

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    async def generate(self, prompt: str, system_prompt: str = "") -> dict:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "format": "json",  # Заставляем модель отдавать валидный JSON
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(f"{self.host}/api/generate", json=payload)
                response.raise_for_status()
                raw_text = response.json()["response"]
                # Очистка от markdown-оберток, если модель их добавила
                raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                return json.loads(raw_text)
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            return {"error": str(e)}
