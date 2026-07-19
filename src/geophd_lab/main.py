from fastapi import FastAPI
from geophd_lab.core.commander import DissertationCommander
from geophd_lab.core.config import load_config
import logging

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="GeoPhD AI Lab v1.1", version="1.1.0")

config = load_config()
commander = DissertationCommander(config)


@app.post("/task")
async def submit_task(task: dict):
    return await commander.process_task(task)


@app.get("/health")
async def health():
    return {"status": "ok", "system": "GeoPhD AI Lab v1.1"}
