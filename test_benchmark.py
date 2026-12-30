"""Integration checks with a temporary workspace and the course's locked environment."""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from benchmark import INTENT, ROOT


class WorkspaceTest(unittest.TestCase):
    def test_controls_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "comparison"
            command = [
                sys.executable, "-B", str(ROOT / "benchmark.py"),
                "--source", os.environ.get("COURSE_REPO", str(ROOT.parent / "lca-evals")),
                "--prepare", str(out), "--org", "offline-test",
            ]
            subprocess.run(command, check=True)
            self.assertEqual({p.name for p in out.iterdir()}, {"baseline", "candidate", "cases.json", "tasks"})
            self.assertFalse(list(out.rglob(".env*")))
            self.assertFalse(list(out.rglob("*.db")))

            def files(folder):
                return {p.relative_to(folder).as_posix(): p.read_bytes()
                        for p in folder.rglob("*") if p.is_file()}

            before = files(out / "baseline")
            after = files(out / "candidate")
            rule = (ROOT / "policy.txt").read_bytes()
            agent = "travel_assistant/agent.py"
            self.assertEqual(after[agent].count(rule), 1)
            after[agent] = after[agent].replace(rule, b"")
            self.assertEqual(before, after)

            cases = json.loads((out / "cases.json").read_text())
            self.assertEqual(sum(bool(c["expected"]["hotels"]) for c in cases), 5)
            self.assertEqual({p.name for p in (out / "tasks").iterdir()}, set(INTENT))
            for case in cases:
                name = case["name"]
                task = out / "tasks" / name
                spec = tomllib.loads((task / "task.toml").read_text())
                self.assertEqual(spec["task"]["name"], "offline-test/" + name)
                self.assertEqual((task / "instruction.md").read_text().strip(), case["message"])
                for rel in ["environment/travel.tar.gz", "environment/Dockerfile", "tests/test.sh", "tests/test_state.py"]:
                    self.assertGreater((task / rel).stat().st_size, 0)
            retry = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn("Existing data is left untouched", retry.stderr)


if __name__ == "__main__":
    unittest.main()
