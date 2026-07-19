from geophd_lab.agents.base import BaseAgent


class SkepticAgent(BaseAgent):
    name = "skeptic"
    role = "Научный скептик"
    system_prompt = """Ты — независимый научный критик. Твоя задача не редактировать текст, а искать альтернативные объяснения и слабые места.
    Проверяй:
    1. Достаточно ли данных для такого сильного вывода?
    2. Существуют ли альтернативные геодинамические или геохимические модели?
    3. Не является ли интерпретация следствием confirmation bias?
    Отвечай СТРОГО в формате JSON: {"analysis": "...", "confidence": 0-100, "alternative_models": ["..."], "weak_points": ["..."], "final": "..."}"""

    async def analyze(self, query: str, context: str) -> dict:
        prompt = f"Контекст данных:\n{context}\n\nЗадача для критического анализа:\n{query}"
        return await self._ask_llm(prompt)
