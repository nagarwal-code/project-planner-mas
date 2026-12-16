# Project Planner (multi-agent)

You type a project goal. A small team of AI agents (built with CrewAI, running on Groq) turns it into a plan and saves it as `project_plan.md`.

## How it works

1. **Requirements Analyst** (AI) lists the scope and assumptions.
2. **Planner** (AI) creates tasks: id, owner, days, and which tasks must finish first.
3. **Python code (no AI)** in `schedule.py` rejects missing or circular dependencies, rejects "Me" doing two tasks at once, and works out the start and end day of each task. If the plan is bad, the Planner is told why and tries again (up to 3 times).
4. **Risk Manager** (AI) lists the top 5 risks with fixes.
5. **Reviewer** (AI) checks the plan against a checklist (scope covered, nothing missing, fits the deadline, owners fit the team, realistic) and approves it or sends feedback to the Planner. This repeats for at most 3 rounds.

`project_plan.md` starts with a status line saying **APPROVED** or **NOT APPROVED**. If the Reviewer never approved the plan, it says so and shows the last feedback.

All agents use `groq/openai/gpt-oss-120b` with `max_tokens=3000`. On a Groq rate limit error the program waits and retries by itself, so a run can sometimes pause for a minute or two.

## Setup

You need Python 3.10 or newer and a free key from https://console.groq.com.

```
python3.12 -m venv .venv          # or: uv venv --python 3.12
source .venv/bin/activate
pip install "crewai[litellm]" python-dotenv flask pytest
```

Create a file called `.env` next to `planner.py` containing your key:

```
GROQ_API_KEY=your-key-here
```

`.env` is in `.gitignore`, so it is never committed.

## Run (web page)

```
python app.py
```

Open http://localhost:5000 in your browser, type your goal and click **Make my plan**. Optionally say who is on the team, give a deadline in working days, and tick "for a client" so the plan is sized to your situation (a one-person team gets one task at a time). You see live progress, then a status badge, a colourful timeline, the scope and the top 5 risks. The result is also saved in `project_plan.md`. Press Ctrl+C in the terminal to stop the page.

## Run (terminal only)

```
python planner.py
```

Type your project goal when asked, then wait. The result is saved in `project_plan.md`.

## Test

```
pytest
```

The tests cover the dependency check and the schedule in `schedule.py` (no AI or internet needed).

## Files

- `app.py` – the web page's small server (Flask)
- `templates/index.html` – the page itself (look, progress, timeline)
- `planner.py` – the agents and the main program
- `schedule.py` – dependency check and schedule (plain Python)
- `test_schedule.py`, `test_app.py` – tests
