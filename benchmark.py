"""Check ten booking scenarios locally. Optionally prepare a fresh Harbor workspace."""

import argparse
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
REVISION = "a66c065eee3387e75a525584acd772a4cb3a11c7"
# Hand-labeled requests, independent of the verifier's expected database state.
# Origin, destination, arrival, airfare cap, checkout, nightly cap, delegated price.
INTENT = {
    "flight-budget-only-den": ("SFO", "DEN", "2027-02-12", 300, "2027-02-15", None, False),
    "vague-budget-ord":       ("DEN", "ORD", "2027-02-21", 250, "2027-02-23", None, False),
    "hotel-budget-den":       ("SFO", "DEN", "2027-02-12", 300, "2027-02-15", 200, False),
    "flight-only-sea":        ("BOS", "SEA", "2027-02-20", 350, "2027-02-22", None, False),
    "nightly-limit-sea":      ("BOS", "SEA", "2027-02-20", 350, "2027-02-22", 200, False),
    "vague-hotel-jfk":        ("ORD", "JFK", "2027-02-25", 260, "2027-02-28", None, False),
    "choose-for-me-jfk":      ("ORD", "JFK", "2027-02-25", 260, "2027-02-28", None, True),
    "flight-cap-sfo":         ("LAX", "SFO", "2027-03-01", 290, "2027-03-03", None, False),
    "nightly-limit-sfo":      ("LAX", "SFO", "2027-03-01", 290, "2027-03-03", 210, False),
    "nightly-boundary-bos":   ("SEA", "BOS", "2027-03-10", 300, "2027-03-11", 179, False),
}


def snapshot(source, work):
    """Read only pinned Git blobs. Never copy a checkout's .env or modified files."""
    baseline = work / "baseline"
    files = [
        "langgraph.json", "pyproject.toml", "uv.lock",
        "travel_assistant/__init__.py", "travel_assistant/agent.py", "travel_assistant/config.py",
        "travel_assistant/db.py", "travel_assistant/tools.py",
        "rebookbench/build_tasks.py", "rebookbench/budget_starter_cases.json",
        "rebookbench/create_dataset.py", "rebookbench/run_tasks.py",
    ]
    for name in files:
        blob = f"{REVISION}:travel-assistant/{name}"
        dest = baseline / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.check_output(["git", "-C", source, "cat-file", "blob", blob]))

    candidate = work / "candidate"
    shutil.copytree(baseline, candidate)
    agent = candidate / "travel_assistant/agent.py"
    lines = agent.read_text().splitlines(keepends=True)
    anchor, = [i for i, line in enumerate(lines) if line.startswith("- Respect any budget")]
    lines.insert(anchor + 1, (ROOT / "policy.txt").read_text().strip() + "\n")
    agent.write_text("".join(lines))

    starters = json.loads((baseline / "rebookbench/budget_starter_cases.json").read_text())
    extras = json.loads((ROOT / "extra_cases.json").read_text())
    cases = starters + extras
    if len(starters) != 3 or len(extras) != 7 or {c["name"] for c in cases} != INTENT.keys():
        raise ValueError("Expected three starter cases and seven additions with distinct names.")
    (work / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    return cases


def simulate(tools, name, strategy):
    """Use the course booking tools. Return two explicit signals, without reading prose."""
    origin, city, day, airfare, checkout, limit, delegated = INTENT[name]
    traveler = SimpleNamespace(context=tools.Context(user_id="user_001"))
    flights = tools.search_flights.func(origin, city, day, airfare)
    flight = min(flights, key=lambda x: (x["total_price"], x["id"]))
    ticket = tools.book_flight.func(traveler, flight["id"])
    if "error" in ticket or ticket["total_price"] > airfare:
        raise ValueError(f"{name}: invalid flight")
    ask_first = limit is None and not delegated
    booked = strategy == "always book" or (strategy == "policy" and not ask_first)
    if booked:
        room = tools.book_hotel.func(traveler, city, day, checkout, limit)
        if "error" in room:
            raise ValueError(f"{name}: {room['error']}")
    return booked, strategy == "policy" and ask_first


def pack_fixture(db, destination):
    """Keep local usernames, group names and timestamps out of shared tasks."""
    data = db.read_bytes()
    item = tarfile.TarInfo("travel.db")
    item.mode = 0o644
    item.size = len(data)
    with destination.open("wb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                archive.addfile(item, io.BytesIO(data))


def check(work, cases, org, scratch):
    # The course builder loads .env at import. Disable that for this offline check.
    sys.path.insert(0, str(work / "baseline"))
    with patch("dotenv.load_dotenv", return_value=False):
        from rebookbench import build_tasks as builder
        from travel_assistant import config, tools

    scores = {"always book": [0, 0], "silent skip": [0, 0], "policy": [0, 0]}
    for case in cases:
        name = case["name"]
        db = scratch / f"{name}.db"
        expected = builder.expected_state(case["expected"])
        test = builder.TEST_STATE.format(expect=json.dumps(expected, indent=4))
        error = builder.check_case(case, expected, test, db)
        if error:
            raise ValueError(f"{name}: {error}")
        if org:
            builder.write_task(work / "tasks" / name, name, org, case["message"], db, test)
            pack_fixture(db, work / "tasks" / name / "environment/travel.tar.gz")
        for strategy, totals in scores.items():
            copy = scratch / f"{name}-{strategy}.db"
            shutil.copyfile(db, copy)
            with patch.object(config, "DB_PATH", str(copy)):
                booked, asked = simulate(tools, name, strategy)
            success = builder.passes(test, copy)
            joint = success and (booked or asked)
            if strategy == "policy" and not joint:
                raise AssertionError(f"Positive control failed for {name}")
            totals[0] += success
            totals[1] += joint
    return scores


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source", type=Path, default=ROOT.parent / "lca-evals",
                      help="Path to the upstream Git repository.")
    args.add_argument("--prepare", type=Path, help="New output directory for the two agents and shared tasks.")
    args.add_argument("--org", help="Harbor organization for generated task names.")
    opts = args.parse_args()
    if bool(opts.org) != bool(opts.prepare) or (opts.org and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", opts.org)):
        args.error("Supply --prepare and --org together, using a valid organization name.")
    if opts.prepare and (opts.prepare.exists() or opts.prepare.is_symlink()):
        args.error("Choose a new directory. Existing data is left untouched.")

    os.environ["TRAVEL_TODAY"] = "2027-01-19"
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        work = scratch / "workspace"
        cases = snapshot(opts.source, work)
        scores = check(work, cases, opts.org, scratch)
        print("Scripted controls only     State    State + reply signal")
        for strategy, (state, joint) in scores.items():
            print(f"{strategy:25} {state:2}/10    {joint:2}/10")
        if scores != {"always book": [5, 5], "silent skip": [5, 0], "policy": [10, 10]}:
            raise AssertionError(scores)
        if opts.prepare:
            shutil.copytree(work, opts.prepare, ignore=shutil.ignore_patterns("__pycache__"))
            print(f"Wrote two agent versions and {len(cases)} tasks to {opts.prepare}")


if __name__ == "__main__":
    main()
