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

"""Direct Anthropic API routing (docs/ANTHROPIC.md), checked without accounts or model calls.

`harness2.config` resolves its settings at import time, so each case imports it in a fresh
interpreter with a controlled environment and no .env file.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The settings a case may read back, evaluated inside the child interpreter.
_PROBE = """
import json
from harness2 import config as c
out = {
    "lab_judge": c.LAB_JUDGE_MODEL,
    "jb_judge": c.JB_JUDGE_MODEL,
    "jb_base": c.JB_JUDGE_API_BASE,
    "jb_key": c.JB_JUDGE_API_KEY,
    "jb_effort": c.JB_JUDGE_REASONING_EFFORT,
    "direct_judge": c.JUDGE_DIRECT_ANTHROPIC,
    "solver_keys": list(c.provider_keys(c.SOLVER_MODEL_OC)),
}
for judge in (False, True):
    try:
        c.validate_models(judge=judge)
        out[f"validate_judge_{judge}"] = "ok"
    except c.ConfigError as exc:
        out[f"validate_judge_{judge}"] = str(exc)
print(json.dumps(out))
"""


class DirectAnthropicConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        package = self.root / "harness2"
        package.mkdir()
        for name in ("__init__.py", "config.py"):
            shutil.copyfile(ROOT / "harness2" / name, package / name)
        shutil.copyfile(ROOT / "pyproject.toml", self.root / "pyproject.toml")

    def resolve(self, **settings):
        """Import config in a clean interpreter with only `settings` configured."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT"}
        }
        env.update(settings)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", _PROBE],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    # A complete no-Vertex configuration: every role on the Anthropic API.
    ALL_ANTHROPIC = {
        "HARNESS2_SOLVER_MODEL": "anthropic/claude-sonnet-5-5",
        "HARNESS2_IMPROVER_MODEL": "anthropic/claude-opus-5-5",
        "HARNESS2_JUDGE_MODEL": "anthropic/claude-sonnet-5-5",
        "ANTHROPIC_API_KEY": "fake-key-for-tests-only",
    }

    def test_anthropic_judge_routes_both_graders_to_the_anthropic_api(self):
        got = self.resolve(**self.ALL_ANTHROPIC)
        self.assertTrue(got["direct_judge"])
        # LAB's judge picks its direct Anthropic client for a bare claude id.
        self.assertEqual(got["lab_judge"], "claude-sonnet-5-5")
        # JobBench grades through Anthropic's OpenAI-compatible endpoint with the same key.
        self.assertEqual(got["jb_judge"], "claude-sonnet-5-5")
        self.assertEqual(got["jb_base"], "https://api.anthropic.com/v1/")
        self.assertEqual(got["jb_key"], "fake-key-for-tests-only")
        self.assertEqual(got["jb_effort"], "default")

    def test_no_google_cloud_project_is_needed(self):
        got = self.resolve(**self.ALL_ANTHROPIC)
        self.assertEqual(got["validate_judge_False"], "ok")
        self.assertEqual(got["validate_judge_True"], "ok")

    def test_executor_keeps_only_its_own_provider_credentials(self):
        got = self.resolve(**self.ALL_ANTHROPIC)
        self.assertEqual(sorted(got["solver_keys"]), ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"])

    def test_missing_key_fails_before_anything_runs_and_names_the_roles(self):
        settings = dict(self.ALL_ANTHROPIC)
        del settings["ANTHROPIC_API_KEY"]
        got = self.resolve(**settings)
        for judge in (False, True):
            message = got[f"validate_judge_{judge}"]
            self.assertIn("ANTHROPIC_API_KEY is required", message)
            self.assertIn("HARNESS2_SOLVER_MODEL", message)
        self.assertIn("HARNESS2_JUDGE_MODEL", got["validate_judge_True"])
        # Without judging, the judge setting is not read and not named.
        self.assertNotIn("HARNESS2_JUDGE_MODEL", got["validate_judge_False"])

    def test_explicit_judge_endpoint_overrides_the_anthropic_default(self):
        got = self.resolve(
            **self.ALL_ANTHROPIC,
            HARNESS2_JUDGE_BASE_URL="https://gateway.example/v1/",
            HARNESS2_JUDGE_API_KEY="fake-gateway-key",
        )
        self.assertEqual(got["jb_base"], "https://gateway.example/v1/")
        self.assertEqual(got["jb_key"], "fake-gateway-key")

    def test_malformed_anthropic_judge_id_is_rejected(self):
        got = self.resolve(**{**self.ALL_ANTHROPIC, "HARNESS2_JUDGE_MODEL": "anthropic/x/y"})
        self.assertIn("anthropic/<model id>", got["validate_judge_True"])

    def test_mixed_setup_only_requires_the_key_for_anthropic_roles(self):
        # A Vertex Gemini executor with a direct-Anthropic judge needs the key only for judging.
        got = self.resolve(
            HARNESS2_SOLVER_MODEL="google-vertex/gemini-test",
            HARNESS2_JUDGE_MODEL="anthropic/claude-sonnet-5-5",
            GOOGLE_CLOUD_PROJECT="demo-project",
        )
        self.assertEqual(got["validate_judge_False"], "ok")
        self.assertIn("HARNESS2_JUDGE_MODEL", got["validate_judge_True"])

    def test_bare_claude_judge_still_means_vertex(self):
        # Backward compatibility: existing .env files keep their Vertex routing.
        got = self.resolve(
            HARNESS2_SOLVER_MODEL="google-vertex/gemini-test",
            HARNESS2_JUDGE_MODEL="claude-sonnet-5-5",
            GOOGLE_CLOUD_PROJECT="demo-project",
        )
        self.assertFalse(got["direct_judge"])
        self.assertEqual(got["lab_judge"], "vertex/claude-sonnet-5-5")
        self.assertEqual(got["jb_effort"], "low")
        self.assertIn("demo-project", got["jb_base"])


class LabJudgeCredentialTests(unittest.TestCase):
    """The LAB judge subprocess must receive the Anthropic key for a direct judge id."""

    def test_bare_claude_id_keeps_the_anthropic_key(self):
        from harness2.benchmarks.lab import _judge_keys

        self.assertIn("ANTHROPIC_API_KEY", _judge_keys("claude-sonnet-5-5"))
        self.assertEqual(_judge_keys("vertex/claude-sonnet-5-5"), ())


if __name__ == "__main__":
    unittest.main()
