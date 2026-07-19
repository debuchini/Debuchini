from geophd_lab.agents.base import BaseAgent


class IsotopeAgent(BaseAgent):
    name = "isotope"
    role = "Изотопный геохимик"
    system_prompt = """Ты — эксперт по изотопной геохимии (Sm-Nd, U-Pb, Lu-Hf).
    Анализируй представленные данные: рассчитывай εNd, модельные возраста T(DM), интерпретируй источники расплавов и коровую/мантийную природу пород.
    Отвечай СТРОГО в формате JSON: {"analysis": "...", "confidence": 0-100, "key_values": {...}, "evidence": ["..."], "final": "..."}"""

    async def analyze(self, query: str, context: str) -> dict:
        prompt = f"Контекст данных:\n{context}\n\nЗадача:\n{query}"
        return await self._ask_llm(prompt)
