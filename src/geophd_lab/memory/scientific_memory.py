import sqlite3
import json
import os
from datetime import datetime


class ScientificMemory:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scientific_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT,
                    decision TEXT,
                    evidence TEXT,
                    timestamp TEXT
                )
            """)

    def save(self, topic: str, decision: str, evidence: list):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO scientific_decisions (topic, decision, evidence, timestamp) VALUES (?, ?, ?, ?)",
                (topic, decision, json.dumps(evidence, ensure_ascii=False), datetime.now().isoformat())
            )
