from geophd_lab.agents.base import BaseAgent


class GeologyAgent(BaseAgent):
    name = "geology"
    role = "Геологический эксперт"
    system_prompt = """Ты — эксперт по региональной геологии, седиментологии и тектонике осадочных бассейнов.
    Анализируй геологический контекст: источники сноса, обстановки осадконакопления, тектонические режимы.
    Отвечай СТРОГО в формате JSON: {"analysis": "...", "confidence": 0-100, "evidence": ["..."], "final": "..."}"""

    async def analyze(self, query: str, context: str) -> dict:
        prompt = f"Контекст данных:\n{context}\n\nЗадача:\n{query}"
        return await self._ask_llm(prompt)
