class TaskRouter:
    def select_agents(self, task_query: str) -> list[str]:
        text = task_query.lower()
        agents = []

        if any(x in text for x in ["sm-nd", "изотоп", "εnd", "t(dm)", "u-pb", "циркон"]):
            agents.append("isotope")
        if any(x in text for x in ["геолог", "бассейн", "источник", "седимент", "тектоник"]):
            agents.append("geology")
        if any(x in text for x in ["провер", "оппонент", "вак", "ошибка"]):
            agents.append("reviewer")
        if any(x in text for x in ["альтернатив", "сомнен", "ксенокрист", "переинтерпрет"]):
            agents.append("skeptic")

        # Если ничего не подошло, по умолчанию запускаем скептика и ревьюера для безопасности
        if not agents:
            agents = ["reviewer", "skeptic"]

        return list(set(agents))  # Убираем дубликаты
