#!/usr/bin/env python3
"""
app.py — Flask сервер для Value Betting MVP
"""

import threading
import time
import traceback
from flask import Flask, render_template, request, jsonify

from core import run_pipeline, DEFAULT_CONFIG

app = Flask(__name__)

# Хранилище состояния задачи
job_state = {
    "status": "idle",        # idle | running | done | error
    "logs": [],
    "result": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
}
job_lock = threading.Lock()


def log_collector(msg: str):
    """Собирает логи в job_state."""
    with job_lock:
        job_state["logs"].append({
            "time": time.strftime("%H:%M:%S"),
            "msg": msg,
        })


def run_job(config: dict):
    """Фоновый запуск пайплайна."""
    try:
        with job_lock:
            job_state["status"] = "running"
            job_state["logs"] = []
            job_state["result"] = None
            job_state["error"] = None
            job_state["started_at"] = time.time()

        result = run_pipeline(config, log_fn=log_collector)

        with job_lock:
            job_state["result"] = result
            job_state["status"] = "done"
            job_state["finished_at"] = time.time()
        log_collector("✅ Готово!")

    except Exception as e:
        with job_lock:
            job_state["status"] = "error"
            job_state["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            job_state["finished_at"] = time.time()
        log_collector(f"❌ Ошибка: {e}")


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", default_config=DEFAULT_CONFIG)


@app.route("/api/run", methods=["POST"])
def api_run():
    with job_lock:
        if job_state["status"] == "running":
            return jsonify({"ok": False, "error": "Задача уже выполняется"}), 409

    data = request.get_json(silent=True) or {}
    config = {}

    if "league_code" in data:
        config["league_code"] = str(data["league_code"]).strip().upper() or "E0"
    if "test_season" in data:
        config["test_season"] = str(data["test_season"]).strip()
    if "train_seasons" in data and isinstance(data["train_seasons"], list):
        config["train_seasons"] = [str(s).strip() for s in data["train_seasons"]]
    if "value_threshold" in data:
        try:
            config["value_threshold"] = float(data["value_threshold"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Неверный value_threshold"}), 400

    t = threading.Thread(target=run_job, args=(config,), daemon=True)
    t.start()

    return jsonify({"ok": True, "message": "Задача запущена"})


@app.route("/api/status")
def api_status():
    with job_lock:
        return jsonify({
            "status": job_state["status"],
            "logs": job_state["logs"][-50:],
            "started_at": job_state["started_at"],
            "finished_at": job_state["finished_at"],
        })


@app.route("/api/results")
def api_results():
    with job_lock:
        if job_state["status"] != "done":
            return jsonify({"ok": False, "error": "Результатов пока нет"}), 404
        result = job_state["result"]
        return jsonify({"ok": True, "result": result})


@app.route("/api/error")
def api_error():
    with job_lock:
        return jsonify({"error": job_state["error"]})


if __name__ == "__main__":
    print("=" * 55)
    print("  ⚽  Value Betting MVP — Web Interface")
    print("  🌐  http://127.0.0.1:5000")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000, debug=False)
