import logging
from geophd_lab.core.router import TaskRouter
from geophd_lab.memory.scientific_memory import ScientificMemory
from geophd_lab.knowledge.manager import KnowledgeManager
from geophd_lab.agents.isotope import IsotopeAgent
from geophd_lab.agents.geology import GeologyAgent
from geophd_lab.agents.reviewer import ReviewerAgent
from geophd_lab.agents.skeptic import SkepticAgent

logger = logging.getLogger(__name__)


class DissertationCommander:
    def __init__(self, config: dict):
        self.router = TaskRouter()
        self.memory = ScientificMemory(config["memory"]["db_path"])
        self.knowledge = KnowledgeManager(config["rag"])

        # Реестр агентов
        self.agents = {
            "isotope": IsotopeAgent(config["agents"]["agents"]["isotope_geochemist"]),
            "geology": GeologyAgent(config["agents"]["agents"]["geological_expert"]),
            "reviewer": ReviewerAgent(config["agents"]["agents"]["vak_reviewer"]),
            "skeptic": SkepticAgent(config["agents"]["agents"]["vak_reviewer"]),  # Используем те же настройки модели
        }

    async def process_task(self, task: dict) -> dict:
        query = task.get("query", "")
        task_id = task.get("id", "unknown")

        # 1. Маршрутизация
        agent_names = self.router.select_agents(query)
        logger.info(f"Task {task_id} routed to agents: {agent_names}")

        # 2. Получение контекста из RAG
        context_docs = await self.knowledge.retrieve(query, top_k=3)
        context_str = "\n---\n".join(context_docs) if context_docs else "Контекст не найден."

        # 3. Последовательное выполнение агентов
        results = []
        for name in agent_names:
            agent = self.agents.get(name)
            if agent:
                res = await agent.analyze(query, context_str)
                results.append(res)

        # 4. Сохранение в научную память
        for res in results:
            self.memory.save(
                topic=query[:50],
                decision=res.get("final", ""),
                evidence=res.get("evidence", []),
            )

        return {"task_id": task_id, "agents_used": agent_names, "results": results}
