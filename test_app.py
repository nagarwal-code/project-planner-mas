import time

import app as web
import planner


def test_empty_goal_rejected():
    res = web.app.test_client().post("/start", json={"goal": "  "})
    assert res.status_code == 400


def test_second_start_while_running_rejected(monkeypatch):
    monkeypatch.setitem(web.job, "state", "running")
    res = web.app.test_client().post("/start", json={"goal": "x"})
    assert res.status_code == 409


def test_run_finishes_and_result_is_served(monkeypatch):
    fake = {"goal": "g", "rows": [], "total": 0, "approved": True}
    monkeypatch.setattr(planner, "run_planner", lambda goal: fake)
    monkeypatch.setattr(planner, "save_plan", lambda result: None)
    client = web.app.test_client()
    assert client.post("/start", json={"goal": "g"}).status_code == 200
    for _ in range(50):
        status = client.get("/status").get_json()
        if status["state"] != "running":
            break
        time.sleep(0.05)
    assert status["state"] == "done" and status["result"] == fake


def test_failure_is_reported(monkeypatch):
    def boom(goal):
        raise RuntimeError("nope")
    monkeypatch.setattr(planner, "run_planner", boom)
    client = web.app.test_client()
    client.post("/start", json={"goal": "g"})
    for _ in range(50):
        status = client.get("/status").get_json()
        if status["state"] != "running":
            break
        time.sleep(0.05)
    assert status["state"] == "error" and "nope" in status["error"]
