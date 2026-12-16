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
    monkeypatch.setattr(planner, "run_planner", lambda goal, team, deadline, client: fake)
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
    def boom(*args):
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


def test_bad_deadline_rejected():
    for bad in ("abc", "-3", "0", "2.5", 5000):
        res = web.app.test_client().post("/start", json={"goal": "g", "deadline": bad})
        assert res.status_code == 400, bad


def test_form_fields_reach_planner(monkeypatch):
    seen = {}
    def fake_run(goal, team, deadline, client):
        seen.update(team=team, deadline=deadline, client=client)
        return {}
    monkeypatch.setattr(planner, "run_planner", fake_run)
    monkeypatch.setattr(planner, "save_plan", lambda result: None)
    client = web.app.test_client()
    client.post("/start", json={"goal": "g", "team": "", "deadline": "20", "client": True})
    for _ in range(50):
        if client.get("/status").get_json()["state"] != "running":
            break
        time.sleep(0.05)
    assert seen == {"team": "just me", "deadline": 20, "client": True}


def test_deadline_text_is_decided_by_python():
    assert "FITS" in planner.deadline_text(20, 20)
    assert "TOO LONG" in planner.deadline_text(20, 21)
    assert "none" in planner.deadline_text(None, 21)
