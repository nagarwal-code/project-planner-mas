"""Web page for the planner. Run:  python app.py   then open http://localhost:5000"""

import threading

from flask import Flask, jsonify, render_template, request

import planner

app = Flask(__name__)

# The state of the current run. One run at a time is enough on your own computer.
job = {"state": "idle", "log": [], "result": None, "error": None}


def add_to_log(message):
    print(message)
    job["log"].append(message.strip())


planner.log = add_to_log  # make planner.py report its progress to the page


def work(goal, team, deadline, client):
    """Runs in the background so the page stays responsive while the agents think."""
    try:
        result = planner.run_planner(goal, team, deadline, client)
        planner.save_plan(result)  # still writes project_plan.md too
        job["result"] = result
        job["state"] = "done"
    except Exception as problem:
        job["error"] = f"{type(problem).__name__}: {problem}"
        job["state"] = "error"


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/start")
def start():
    data = request.get_json(silent=True) or {}
    goal = str(data.get("goal", "")).strip()
    if not goal:
        return jsonify(error="Please type a project goal."), 400
    team = str(data.get("team", "")).strip()[:100] or "just me"  # short, to keep prompts small
    deadline = data.get("deadline")
    if deadline in ("", None):
        deadline = None
    elif not str(deadline).isdigit() or not 1 <= int(deadline) <= 1000:
        return jsonify(error="Deadline must be a whole number of working days."), 400
    else:
        deadline = int(deadline)
    if job["state"] == "running":
        return jsonify(error="A plan is already being made."), 409
    job.update(state="running", log=[], result=None, error=None)
    threading.Thread(target=work, args=(goal, team, deadline, bool(data.get("client"))), daemon=True).start()
    return jsonify(ok=True)


@app.get("/status")
def status():
    return jsonify(job)


if __name__ == "__main__":
    app.run(port=5000)
