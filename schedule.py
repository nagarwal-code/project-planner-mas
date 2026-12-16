"""Plain Python (no AI): check task dependencies and work out the schedule.

A task is a dict like:
    {"id": "T1", "owner": "Dev", "days": 3, "depends_on": ["T0"]}
"""


def validate(tasks):
    """Raise ValueError if ids repeat, a dependency is missing, or there is a loop."""
    ids = [t["id"] for t in tasks]
    for i in ids:
        if ids.count(i) > 1:
            raise ValueError(f"Duplicate task id: {i}")

    for t in tasks:
        for dep in t["depends_on"]:
            if dep not in ids:
                raise ValueError(f"Task {t['id']} depends on missing task {dep}")
        if t["days"] <= 0:
            raise ValueError(f"Task {t['id']} must take at least 1 day")

    # Loop check: walk each task's dependencies; meeting a task already on the
    # current path means the tasks wait on each other in a circle.
    deps = {t["id"]: t["depends_on"] for t in tasks}
    done = set()

    def visit(task_id, path):
        if task_id in path:
            loop = path[path.index(task_id):] + [task_id]
            raise ValueError("Circular dependency: " + " -> ".join(loop))
        if task_id in done:
            return
        for dep in deps[task_id]:
            visit(dep, path + [task_id])
        done.add(task_id)

    for i in ids:
        visit(i, [])


def make_schedule(tasks):
    """Return (rows, total_days). Each row is the task plus start_day and end_day.

    A task starts the day after its last dependency ends (day 1 if it has none).
    """
    validate(tasks)
    by_id = {t["id"]: t for t in tasks}
    end = {}

    def end_day(task_id):
        if task_id not in end:
            t = by_id[task_id]
            start = max((end_day(d) for d in t["depends_on"]), default=0) + 1
            end[task_id] = start + t["days"] - 1
        return end[task_id]

    rows = []
    for t in tasks:
        e = end_day(t["id"])
        rows.append({**t, "start_day": e - t["days"] + 1, "end_day": e})
    return rows, max(end.values(), default=0)


def check_not_double_booked(rows, owner="Me"):
    """Raise ValueError if one person (the owner) has two tasks on the same day."""
    mine = sorted((r for r in rows if r["owner"] == owner), key=lambda r: r["start_day"])
    for a, b in zip(mine, mine[1:]):
        if b["start_day"] <= a["end_day"]:
            raise ValueError(f"{owner} is one person and cannot do {a['id']} and {b['id']} on the same days; "
                             "make one depend on the other")
