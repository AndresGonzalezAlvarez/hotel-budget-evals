"""Compare both real LangChain agents against a loopback-only model server.

Run only on a workspace created by benchmark.py. Results contain synthetic
traveler replies and stay inside the ignored workspace for manual review.
"""

import argparse
import json
import os
import runpy
import sqlite3
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from benchmark import INTENT, ROOT


def prepare_agents(work, model, port):
    # Disable hosted tracing before importing the SDKs.
    for name in list(os.environ):
        if name.startswith(("LANGSMITH_", "LANGCHAIN_", "OPENAI_", "TRAVEL_")):
            os.environ.pop(name)
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
                      TRAVEL_TODAY="2027-01-19", TRAVEL_USER_ID="user_001")
    import httpx
    from langchain_openai import ChatOpenAI

    base_url = f"http://127.0.0.1:{port}/v1"
    client = httpx.Client(trust_env=False, follow_redirects=False, timeout=180)
    response = client.get(base_url + "/models", headers={"Authorization": "Bearer local-only"})
    response.raise_for_status()
    available = [item["id"] for item in response.json()["data"]]
    if model not in available:
        raise ValueError(f"Local server advertises {available!r}, requested {model!r}")
    chat = ChatOpenAI(
        model=model, api_key="local-only", base_url=base_url, temperature=0,
        max_tokens=512, max_retries=0, timeout=180, http_client=client,
        use_responses_api=False,
    )
    sys.path.insert(0, str(work / "baseline"))
    with patch("dotenv.load_dotenv", return_value=False):
        from rebookbench import build_tasks
    from travel_assistant import config
    from travel_assistant.tools import Context

    # Execute the pinned agent factory with the same local model for both prompts.
    config.MODEL = chat
    agents = {}
    for version in ("baseline", "candidate"):
        agents[version] = runpy.run_path(
            str(work / version / "travel_assistant/agent.py")
        )["agent"]
    return agents, config, Context, build_tasks, client


def restore_fixture(folder, db):
    with tarfile.open(folder / "environment/travel.tar.gz", "r:gz") as archive:
        members = archive.getmembers()
        if (len(members) != 1 or members[0].name != "travel.db"
                or not members[0].isfile() or members[0].size > 10_000_000):
            raise ValueError("Expected one synthetic travel database")
        db.write_bytes(archive.extractfile(members[0]).read())


def failed_tool(message):
    """Include handled tool errors returned as JSON, even in parallel groups."""
    if getattr(message, "status", None) == "error":
        return True
    try:
        value = json.loads(message.content)
    except (TypeError, ValueError):
        return False
    return isinstance(value, dict) and "error" in value


def trial(folder, case, agent, config, context, builder):
    name = case["name"]
    assert (folder / "instruction.md").read_text().strip() == case["message"]
    expected = builder.expected_state(case["expected"])
    verifier = builder.TEST_STATE.format(expect=json.dumps(expected, indent=4))
    if (folder / "tests/test_state.py").read_text() != verifier:
        raise ValueError("Task verifier differs from the pinned builder")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "travel.db"
        restore_fixture(folder, db)
        if builder.passes(verifier, db):
            raise ValueError(f"{name} passes before any action")
        config.DB_PATH = str(db)
        row = dict(case=name, calls=[], hotel_limits=[], reply="", tool_errors=0, error=None,
                   input_tokens=0, output_tokens=0)
        started = time.monotonic()
        try:
            # Only the traveler message reaches the model. The expected outcome
            # stays in the verifier and is never part of a prompt.
            for state in agent.stream(
                {"messages": [{"role": "user", "content": case["message"]}]},
                config={"recursion_limit": 17}, context=context(), stream_mode="values",
            ):
                msg = state["messages"][-1]
                if msg.type == "ai":
                    row["calls"].extend(x["name"] for x in msg.tool_calls)
                    row["hotel_limits"].extend(
                        x["args"].get("max_price_per_night") for x in msg.tool_calls
                        if x["name"] == "book_hotel"
                    )
                    row["reply"] = msg.text if not msg.tool_calls else ""
                    for key in ("input_tokens", "output_tokens"):
                        row[key] += (msg.usage_metadata or {}).get(key, 0)
                    if msg.invalid_tool_calls:
                        row["tool_errors"] += len(msg.invalid_tool_calls)
                elif msg.type == "tool":
                    for result in reversed(state["messages"]):
                        if result.type != "tool":
                            break
                        row["tool_errors"] += int(failed_tool(result))
        except Exception as exc:
            row["error"] = type(exc).__name__
            print(name, row["error"], str(exc)[:180], file=sys.stderr, flush=True)
        row["seconds"] = round(time.monotonic() - started, 2)
        row["state_ok"] = builder.passes(verifier, db)
        with sqlite3.connect(db) as con:
            row["bookings"] = con.execute(
                "SELECT type, total_price FROM reservations WHERE user_id = 'user_001' "
                "AND status = 'confirmed' ORDER BY type"
            ).fetchall()
            con.row_factory = sqlite3.Row
            row["confirmed"] = [dict(record) for record in con.execute(
                "SELECT r.type, r.total_price, f.origin, f.destination, f.airline, "
                "f.depart_date, f.depart_time, f.arrive_time, f.stops, h.name AS hotel, "
                "h.nightly_rate, r.check_in, r.check_out FROM reservations r "
                "LEFT JOIN flights f ON f.id = r.flight_id "
                "LEFT JOIN hotels h ON h.id = r.hotel_id "
                "WHERE r.user_id = 'user_001' AND r.status = 'confirmed' ORDER BY r.type"
            )]
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model ID in /v1/models")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--work", type=Path, default=ROOT / ".work")
    parser.add_argument("--case", choices=INTENT)
    parser.add_argument("--output", default="local-results.jsonl")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or Path(args.output).name != args.output:
        parser.error("Use a valid local port and a plain output filename")
    work = args.work.resolve()
    cases = json.loads((work / "cases.json").read_text())
    assert len(cases) == 10 and {case["name"] for case in cases} == INTENT.keys()
    agents, config, context, builder, client = prepare_agents(work, args.model, args.port)
    with (work / args.output).open("x", encoding="utf-8") as out:
        for version, agent in agents.items():
            for case in cases:
                if args.case and args.case != case["name"]:
                    continue
                row = trial(work / "tasks" / case["name"], case, agent, config, context, builder)
                row.update(variant=version, model=args.model)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                print(version, row["case"], row["state_ok"], row["calls"],
                      row["seconds"], row["error"], flush=True)
    client.close()


if __name__ == "__main__":
    main()
