"""Multi-agent project planner. Run:  python planner.py"""

import time

import litellm
from crewai import LLM, Agent, Crew, Task
from dotenv import load_dotenv
from pydantic import BaseModel

from schedule import check_not_double_booked, make_schedule

load_dotenv()  # reads GROQ_API_KEY from the .env file

# One model for every agent. max_tokens keeps answers short for the free plan.
llm = LLM(model="groq/openai/gpt-oss-120b", max_tokens=3000)

MAX_TRIES = 5


def log(message):
    """Progress messages go through here so the web page (app.py) can show them too."""
    print(message)


def ask(role, instructions, prompt, expected, output_pydantic=None):
    """Run one agent on one job and return its answer.

    If Groq says "too many requests" we wait and try again (30s, 60s, 90s ...).
    With output_pydantic the answer comes back as that structured object.
    """
    agent = Agent(role=role, goal=instructions, backstory=f"You are an expert {role}.", llm=llm)
    task = Task(description=prompt, expected_output=expected, agent=agent, output_pydantic=output_pydantic)
    crew = Crew(agents=[agent], tasks=[task])

    for attempt in range(1, MAX_TRIES + 1):
        try:
            result = crew.kickoff()
            return result.pydantic if output_pydantic else result.raw
        except litellm.RateLimitError:
            if attempt == MAX_TRIES:
                raise
            wait = 30 * attempt
            log(f"  Rate limit hit. Waiting {wait}s then retrying ({attempt}/{MAX_TRIES})...")
            time.sleep(wait)


# The shape of the Planner's answer. CrewAI makes the AI fill in exactly this.
class PlanTask(BaseModel):
    id: str
    name: str
    owner: str
    days: int
    depends_on: list[str]


class Plan(BaseModel):
    tasks: list[PlanTask]


def table_text(rows):
    """Short text table of tasks, used to show a plan to the other agents."""
    lines = [f"{r['id']} | {r['name']} | {r['owner']} | {r['days']}d | day {r['start_day']}-{r['end_day']} | needs: {', '.join(r['depends_on']) or '-'}" for r in rows]
    return "\n".join(lines)


def analyse(goal, context):
    """Agent 1: Requirements Analyst."""
    return ask(
        "Requirements Analyst",
        "Define clear project scope and assumptions.",
        f"Project goal: {goal}\nContext: {context}\n"
        "List the scope (in and out) and key assumptions. Max 12 short bullets. "
        "Do not invent a client or team that the context does not mention.",
        "Two bullet lists: Scope, Assumptions.",
    )


def make_plan(goal, context, scope, notes=""):
    """Agent 2: Planner. Python then checks the plan; if it is bad, the Planner must fix it.

    Returns (rows, total_days) where rows include start_day and end_day.
    """
    for _ in range(3):
        plan = ask(
            "Project Planner",
            "Break a project into tasks with owners, durations and dependencies.",
            f"Goal: {goal}\nContext: {context}\nScope and assumptions:\n{scope}\n{notes}\n"
            "Create 6-12 tasks that cover every scope item. Each has: id (T1, T2...), "
            "name (3-6 words saying what the work is), owner (a role that fits the team; use 'Me' for yourself, and never give 'Me' two tasks on the same days), "
            "days (working days, whole number >= 1), depends_on (ids of tasks that must finish first, [] if none). "
            "Run independent tasks in parallel only if different people do them. Fit the deadline if there is one. "
            "No circular dependencies.",
            "A list of tasks.",
            output_pydantic=Plan,
        )
        tasks = [t.model_dump() for t in plan.tasks]
        try:
            rows, total = make_schedule(tasks)
            check_not_double_booked(rows)  # 'Me' is one person
            return rows, total
        except ValueError as problem:
            log(f"  Plan rejected by checker: {problem}")
            notes = f"{notes}\nYour previous plan was rejected: {problem}. Fix this."
    raise RuntimeError("Planner could not produce a valid plan after 3 tries.")


def find_risks(goal, rows, total):
    """Agent 3: Risk Manager. Sees only the short task table, not the whole chat."""
    return ask(
        "Risk Manager",
        "Find the biggest project risks and how to reduce them.",
        f"Goal: {goal}\nSchedule ({total} working days):\n{table_text(rows)}\n"
        "List the top 5 risks. For each: the risk, then a fix. Keep each to 2 lines.",
        "A numbered list of exactly 5 risks, each with a fix.",
    )


class Review(BaseModel):
    approved: bool
    feedback: str


def review(goal, context, scope, rows, total, deadline, risks):
    """Agent 4: Reviewer. Approves, or says what the Planner must change."""
    return ask(
        "Plan Reviewer",
        "Check a project plan is realistic, complete and sensible.",
        f"Goal: {goal}\nContext: {context}\nScope and assumptions:\n{scope}\n"
        f"Schedule ({total} working days):\n{table_text(rows)}\nRisks:\n{risks}\n"
        f"{deadline_text(deadline, total)}\n"
        "Checklist: (1) every scope item has a task, (2) nothing important is missing "
        "(e.g. content, hosting or launch), (3) the total fits the deadline if there is one, "
        "(4) the owners fit the team, (5) durations and order are realistic. "
        "Approve only if all five pass. Otherwise set approved=false and give short, specific feedback "
        "naming the failed checks.",
        "approved (true/false) and feedback.",
        output_pydantic=Review,
    )


MAX_ROUNDS = 3


def deadline_text(deadline, total):
    """Python does the comparison so the AI does not have to."""
    if not deadline:
        return "Deadline: none given."
    verdict = "FITS" if total <= deadline else "IS TOO LONG"
    return f"Deadline: {deadline} working days. The plan takes {total}, so it {verdict}."


def run_planner(goal, team="just me", deadline=None, client=False):
    """Run all the steps. Returns a dict with everything needed for the final file.

    team, deadline (working days) and client tell the agents who the plan is for.
    """
    context = f"Team: {team}. " + ("Work is for a client." if client else "Personal project: there is no client.")
    if deadline:
        context += f" Deadline: {deadline} working days."
    log("\n[1] Requirements Analyst...")
    scope = analyse(goal, context)

    notes = ""
    for round_number in range(1, MAX_ROUNDS + 1):
        log(f"\n--- Round {round_number} of {MAX_ROUNDS} ---")
        log("[2] Planner (Python then checks dependencies and schedule)...")
        rows, total = make_plan(goal, context, scope, notes)
        log("[3] Risk Manager...")
        risks = find_risks(goal, rows, total)
        log("[4] Reviewer...")
        verdict = review(goal, context, scope, rows, total, deadline, risks)
        log(f"    {'APPROVED' if verdict.approved else 'Not approved'}: {verdict.feedback}")
        if verdict.approved:
            break
        # Give the Planner its old plan plus the Reviewer's feedback.
        notes = f"Your previous plan:\n{table_text(rows)}\nReviewer feedback to address: {verdict.feedback}"

    return {"goal": goal, "context": context, "deadline": deadline, "scope": scope, "rows": rows, "total": total, "risks": risks,
            "approved": verdict.approved, "feedback": verdict.feedback, "rounds": round_number}


def save_plan(result, path="project_plan.md"):
    """Write everything to a Markdown file. The first line says clearly if it was approved."""
    if result["approved"]:
        status = f"**Status: APPROVED** by the Reviewer (round {result['rounds']} of {MAX_ROUNDS})."
    else:
        status = (f"**Status: NOT APPROVED.** The Reviewer never approved this plan after {MAX_ROUNDS} rounds. "
                  f"Last feedback: {result['feedback']}")
    task_lines = [
        f"| {r['id']} | {r['name']} | {r['owner']} | {r['days']} | {r['start_day']}-{r['end_day']} | {', '.join(r['depends_on']) or '-'} |"
        for r in result["rows"]
    ]
    text = "\n".join([
        f"# Project Plan: {result['goal']}", "", status, "", f"_{result['context']}_", "",
        "## Scope and assumptions", "", result["scope"], "",
        f"## Schedule ({result['total']} working days in total)", "", deadline_text(result["deadline"], result["total"]), "",
        "| Task | What | Owner | Days | Days (start-end) | Depends on |",
        "|---|---|---|---|---|---|", *task_lines, "",
        "## Top 5 risks", "", result["risks"], "",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\nSaved to {path}")


if __name__ == "__main__":
    goal = input("What is your project goal? ").strip()
    result = run_planner(goal)
    save_plan(result)
    print("APPROVED" if result["approved"] else f"NOT APPROVED after {MAX_ROUNDS} rounds - see the top of project_plan.md")
