import pytest

from schedule import check_not_double_booked, make_schedule, validate


def task(id, days=1, depends_on=()):
    return {"id": id, "owner": "Someone", "days": days, "depends_on": list(depends_on)}


def test_valid_plan_passes():
    validate([task("A"), task("B", depends_on=["A"])])


def test_missing_dependency_rejected():
    with pytest.raises(ValueError, match="missing task X"):
        validate([task("A", depends_on=["X"])])


def test_circular_dependency_rejected():
    with pytest.raises(ValueError, match="Circular"):
        validate([task("A", depends_on=["C"]), task("B", depends_on=["A"]), task("C", depends_on=["B"])])


def test_task_depending_on_itself_rejected():
    with pytest.raises(ValueError, match="Circular"):
        validate([task("A", depends_on=["A"])])


def test_duplicate_id_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        validate([task("A"), task("A")])


def test_zero_days_rejected():
    with pytest.raises(ValueError, match="at least 1 day"):
        validate([task("A", days=0)])


def test_schedule_numbers():
    # A(2d) and B(3d) run together; C(1d) waits for both; D(2d) waits for C.
    tasks = [
        task("D", 2, ["C"]),  # listed first on purpose: order must not matter
        task("A", 2),
        task("B", 3),
        task("C", 1, ["A", "B"]),
    ]
    rows, total = make_schedule(tasks)
    days = {r["id"]: (r["start_day"], r["end_day"]) for r in rows}
    assert days == {"A": (1, 2), "B": (1, 3), "C": (4, 4), "D": (5, 6)}
    assert total == 6


def test_schedule_rejects_bad_plan():
    with pytest.raises(ValueError):
        make_schedule([task("A", depends_on=["A"])])


def test_one_person_cannot_do_two_tasks_at_once():
    rows, _ = make_schedule([task("A", 2), task("B", 2)])  # both start on day 1
    for r in rows:
        r["owner"] = "Me"
    with pytest.raises(ValueError, match="same days"):
        check_not_double_booked(rows)


def test_one_person_back_to_back_is_fine():
    rows, _ = make_schedule([task("A", 2), task("B", 2, ["A"])])
    for r in rows:
        r["owner"] = "Me"
    check_not_double_booked(rows)


def test_other_owners_can_overlap():
    rows, _ = make_schedule([task("A", 2), task("B", 2)])
    rows[0]["owner"] = "Designer"
    rows[1]["owner"] = "Developer"
    check_not_double_booked(rows)
