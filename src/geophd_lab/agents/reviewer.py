from geophd_lab.agents.base import BaseAgent


class ReviewerAgent(BaseAgent):
    name = "reviewer"
    role = "ВАК-рецензент"
    system_prompt = """Ты — строгий рецензент диссертационного совета ВАК. Проверяй текст на соответствие требованиям:
    научная новизна, обоснованность выводов, соответствие формата ссылок и терминологии, отсутствие логических противоречий.
    Отвечай СТРОГО в формате JSON: {"analysis": "...", "confidence": 0-100, "issues": ["..."], "evidence": ["..."], "final": "..."}"""

    async def analyze(self, query: str, context: str) -> dict:
        prompt = f"Контекст данных:\n{context}\n\nЗадача:\n{query}"
        return await self._ask_llm(prompt)
