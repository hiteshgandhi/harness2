# Copyright 2026 harness2 contributors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Worked scenarios: why this fork exists and how it behaves, as executable examples.

Each test is one story from examples/README.md, told with anonymised personas and synthetic
data. None of them needs an account, a network connection or a real API key; the fake values
below are deliberately shaped so that no secret scanner could mistake them for real ones.

Run just these with:

    python -m pytest tests/test_scenarios.py -v
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAKE_KEY = "fake-anthropic-key-for-examples"
CLAUDE = "claude-sonnet-5-5"

# Settings a scenario reads back from a freshly imported config (config is import-time).
_PROBE = """
import json
from harness2 import config as c
out = {
    "lab_judge": c.LAB_JUDGE_MODEL,
    "jb_judge": c.JB_JUDGE_MODEL,
    "jb_base": c.JB_JUDGE_API_BASE,
    "executor_keeps": sorted(c.provider_keys(c.SOLVER_MODEL_OC)),
    "executor_env": sorted(c.scrub_env(keep=c.provider_keys(c.SOLVER_MODEL_OC))),
}
try:
    c.validate_models(judge=True)
    out["check"] = "ready"
except c.ConfigError as exc:
    out["check"] = str(exc)
print(json.dumps(out))
"""


class Scenario(unittest.TestCase):
    """Shared helper: resolve the configuration a persona would have in .env."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "harness2").mkdir()
        for name in ("__init__.py", "config.py"):
            shutil.copyfile(ROOT / "harness2" / name, self.root / "harness2" / name)
        shutil.copyfile(ROOT / "pyproject.toml", self.root / "pyproject.toml")

    def settings(self, **dotenv) -> dict:
        """What harness2 resolves for `dotenv`, in a clean interpreter with no other secrets."""
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "TMPDIR", "LANG"}}
        env.update(dotenv, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run(
            [sys.executable, "-c", _PROBE],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)


class WhyThisForkExists(Scenario):
    """Upstream assumes Google Cloud. These are the people that assumption leaves out."""

    def test_a_researcher_with_only_an_anthropic_key_is_ready_to_run(self):
        """Researcher A has an Anthropic key and no Google Cloud account at all."""
        got = self.settings(
            HARNESS2_SOLVER_MODEL=f"anthropic/{CLAUDE}",
            HARNESS2_JUDGE_MODEL=f"anthropic/{CLAUDE}",
            ANTHROPIC_API_KEY=FAKE_KEY,
        )
        self.assertEqual(got["check"], "ready")  # no GOOGLE_CLOUD_PROJECT anywhere
        self.assertEqual(got["lab_judge"], CLAUDE)  # LAB grades with the Anthropic client
        self.assertEqual(got["jb_base"], "https://api.anthropic.com/v1/")

    def test_a_team_can_keep_gemini_and_judge_with_claude(self):
        """Team B already runs Gemini on Vertex and wants Claude only as the judge."""
        got = self.settings(
            HARNESS2_SOLVER_MODEL="google-vertex/gemini-example",
            HARNESS2_JUDGE_MODEL=f"anthropic/{CLAUDE}",
            GOOGLE_CLOUD_PROJECT="example-project",
            ANTHROPIC_API_KEY=FAKE_KEY,
        )
        self.assertEqual(got["check"], "ready")
        self.assertEqual(got["jb_judge"], CLAUDE)

    def test_an_existing_vertex_user_sees_no_change(self):
        """User C upgrades with an old .env: a bare claude judge still means Vertex AI."""
        got = self.settings(
            HARNESS2_SOLVER_MODEL="google-vertex/gemini-example",
            HARNESS2_JUDGE_MODEL=CLAUDE,
            GOOGLE_CLOUD_PROJECT="example-project",
        )
        self.assertEqual(got["check"], "ready")
        self.assertEqual(got["lab_judge"], f"vertex/{CLAUDE}")


class HowItProtectsYou(Scenario):
    """Mistakes are caught before money is spent, and secrets stay where they belong."""

    def test_a_forgotten_key_stops_the_run_before_any_paid_call(self):
        """User D sets Claude models but forgets the key: the check names what is missing."""
        got = self.settings(
            HARNESS2_SOLVER_MODEL=f"anthropic/{CLAUDE}",
            HARNESS2_JUDGE_MODEL=f"anthropic/{CLAUDE}",
        )
        self.assertIn("ANTHROPIC_API_KEY is required", got["check"])
        self.assertIn("HARNESS2_SOLVER_MODEL", got["check"])

    def test_the_agent_only_receives_the_one_key_it_needs(self):
        """User E's shell also holds GitHub, AWS and OpenAI tokens; the agent sees none."""
        got = self.settings(
            HARNESS2_SOLVER_MODEL=f"anthropic/{CLAUDE}",
            ANTHROPIC_API_KEY=FAKE_KEY,
            GITHUB_TOKEN="fake-github-token",
            AWS_SECRET_ACCESS_KEY="fake-aws-secret",
            OPENAI_API_KEY="fake-openai-key",
        )
        self.assertEqual(got["executor_keeps"], ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"])
        self.assertIn("ANTHROPIC_API_KEY", got["executor_env"])
        for secret in ("GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY"):
            self.assertNotIn(secret, got["executor_env"])

    def test_no_real_looking_credential_is_committed_anywhere(self):
        """Guard for the whole repository: tracked files contain no real-format secrets."""
        patterns = {
            "Anthropic key": r"sk-ant-(api|admin)\d\d-[A-Za-z0-9_-]{20,}",
            "GitHub token": r"\b(ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}",
            "AWS access key": r"\bAKIA[0-9A-Z]{16}\b",
            "Google API key": r"\bAIza[0-9A-Za-z_-]{35}\b",
            "Private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        }
        try:
            tracked = subprocess.run(
                ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
            ).stdout.split(b"\0")
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("not a git checkout")
        found = []
        for name in filter(None, tracked):
            path = ROOT / name.decode()
            if not path.is_file() or path.stat().st_size > 2_000_000:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            found += [
                f"{kind} in {name.decode()}" for kind, rx in patterns.items() if re.search(rx, text)
            ]
        self.assertEqual(found, [], "possible secrets committed")
        tracked_names = {n.decode() for n in tracked if n}
        self.assertNotIn(".env", tracked_names, "the private .env file must never be committed")


class HowHarness2ImprovesAnAgent(unittest.TestCase):
    """The method itself, on the offline demo's synthetic ledgers (no model, no network).

    The starting harness ships a script that sums only positive amounts, so every credit
    is dropped. One Harness² step should notice the wrong total, fix the script, and file
    a lesson that the next task reads.
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        demo = shutil.which("harness2-demo") or ""
        cmd = [demo] if demo else [sys.executable, "-m", "harness2.cli.demo"]
        r = subprocess.run(
            [*cmd, "--output", str(cls.out), "--k", "1", "--mode", "parallel"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if r.returncode != 0:
            raise AssertionError(r.stdout + r.stderr)
        cls.library = cls.out / "library" / "k1" / "agg" / "accounting" / "harnesses"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_both_tasks_complete(self):
        summary = json.loads((self.out / "demo.json").read_text())
        self.assertEqual((summary["done"], summary["failed"]), (2, 0))

    def test_the_starting_script_has_the_bug(self):
        base = (self.out / "base" / "scripts" / "summarize.py").read_text()
        self.assertIn("if amount > 0", base)

    def test_the_library_harness_carries_the_fix(self):
        # The library keeps the latest adopted harness; by the second task it includes
        # the first task's script fix.
        adopted = self.library / "ledger-2" / "harness" / "scripts" / "summarize.py"
        self.assertNotIn("if amount > 0", adopted.read_text())

    def test_a_transferable_lesson_is_filed_with_its_evidence(self):
        record = (self.library / "ledger-1" / "EXPERIENCE.md").read_text()
        self.assertIn("verdict: helped", record)
        self.assertRegex(record, r"\*\*lesson\*\*: .*both signs")
        self.assertIn("**evidence**", record)

    def test_the_second_task_starts_from_the_first_tasks_lesson(self):
        summary = json.loads((self.out / "demo.json").read_text())
        second = next(t for t in summary["tasks"] if t["task"] == "ledger-2")
        self.assertGreaterEqual(second["library_entries_before"]["agg"], 1)


if __name__ == "__main__":
    unittest.main()
