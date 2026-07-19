from abc import ABC, abstractmethod
from geophd_lab.core.llm import OllamaClient


class BaseAgent(ABC):
    name = "base_agent"
    role = "Base Role"
    system_prompt = "You are an expert."

    def __init__(self, config: dict):
        self.model = config.get("model", "qwen2.5:14b")
        self.llm = OllamaClient(model=self.model)

    @abstractmethod
    async def analyze(self, query: str, context: str) -> dict:
        pass

    async def _ask_llm(self, prompt: str) -> dict:
        return await self.llm.generate(prompt, system_prompt=self.system_prompt)
