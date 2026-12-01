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

"""End-to-end checks of the direct-Anthropic path against a local mock API.

Each test drives a real installed component (the LAB judge, the JobBench judge, the OpenCode
executor) through harness2's own routing and credential handling, with ANTHROPIC_BASE_URL
pointing at `mock_anthropic.MockAnthropic`. A test is skipped when `harness2-setup` has not
installed the component it needs, so the suite stays runnable on a fresh checkout.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from mock_anthropic import MockAnthropic

from harness2 import config

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-sonnet-5-5"
KEY = "fake-key-for-tests-only"


def harness_env(api, *, base_path: str = "", **extra) -> dict[str, str]:
    """A clean environment configured for an all-Anthropic run against `api`.

    `base_path` follows the client's ANTHROPIC_BASE_URL convention: the Anthropic Python SDK
    (LAB judge) appends `/v1` itself, while OpenCode's AI SDK provider expects it in the URL.
    """
    keep = {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(
        {
            "HARNESS2_SOLVER_MODEL": f"anthropic/{MODEL}",
            "HARNESS2_JUDGE_MODEL": f"anthropic/{MODEL}",
            "ANTHROPIC_API_KEY": KEY,
            "ANTHROPIC_BASE_URL": f"{api.base_url}{base_path}",
            # The mock listens on loopback; never send it through an HTTP proxy.
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    env.update(extra)
    return env


def write_catalog(folder: Path) -> Path:
    """A one-model models.dev catalogue, so OpenCode resolves `anthropic/<MODEL>` offline."""
    path = folder / "models.json"
    model = {
        "id": MODEL,
        "name": MODEL,
        "release_date": "2026-01-01",
        "attachment": False,
        "reasoning": False,
        "temperature": True,
        "tool_call": True,
        "limit": {"context": 200000, "output": 8192},
    }
    catalog = {
        "anthropic": {
            "id": "anthropic",
            "name": "Anthropic",
            "env": ["ANTHROPIC_API_KEY"],
            "npm": "@ai-sdk/anthropic",
            "models": {MODEL: model},
        }
    }
    path.write_text(json.dumps(catalog), encoding="utf-8")
    return path


def run_in_harness(script: str, env: dict[str, str], timeout: int = 300) -> dict:
    """Run `script` in a fresh interpreter (config is import-time) and return its JSON line."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AssertionError(f"harness subprocess failed:\n{result.stdout}\n{result.stderr}")
    return json.loads(result.stdout.strip().splitlines()[-1])


class CheckAnthropicScriptTests(unittest.TestCase):
    """scripts/check_anthropic.py, the optional live check, against the mock API."""

    def run_script(self, api, **extra):
        env = harness_env(api, HARNESS2_IMPROVER_MODEL=f"anthropic/{MODEL}", **extra)
        return subprocess.run(
            [sys.executable, "scripts/check_anthropic.py", "--base-url", f"{api.base_url}/v1"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_checks_each_model_once_plus_the_jobbench_endpoint(self):
        with MockAnthropic() as api:
            r = self.run_script(api)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(
            sorted(c.path for c in api.requests),
            ["/v1/chat/completions", "/v1/messages"],
        )
        self.assertNotIn(KEY, r.stdout)

    def test_a_rejected_key_fails_the_check(self):
        with MockAnthropic() as api:
            r = self.run_script(api, ANTHROPIC_API_KEY="")
        self.assertEqual(r.returncode, 1)
        self.assertIn("ANTHROPIC_API_KEY is not set", r.stdout)


@unittest.skipUnless(config.LAB_PYTHON.is_file(), "LAB not installed (harness2-setup lab)")
class LabJudgeTests(unittest.TestCase):
    def test_lab_judge_reaches_the_anthropic_api_with_the_key(self):
        with MockAnthropic() as api:
            # The production path: config resolves the judge id, lab._lab_env scrubs the
            # environment and keeps only the judge's credentials, and LAB's own Judge runs.
            got = run_in_harness(
                """
                import json, subprocess
                from harness2 import config
                from harness2.benchmarks.lab import _judge_keys, _lab_env
                probe = (
                    "import json; from evaluation.judge import Judge; "
                    f"j = Judge({config.LAB_JUDGE_MODEL!r}); "
                    "print(json.dumps({'provider': j.provider, "
                    "'verdict': j.evaluate('Is {x} done?', {'x': 'the task'})}))"
                )
                r = subprocess.run(
                    [str(config.LAB_PYTHON), "-c", probe],
                    cwd=config.lab_repo(),
                    env=_lab_env(keep=_judge_keys(config.LAB_JUDGE_MODEL)),
                    capture_output=True, text=True, timeout=120,
                )
                assert r.returncode == 0, r.stderr
                print(r.stdout.strip().splitlines()[-1])
                """,
                harness_env(api),
            )
        self.assertEqual(got["provider"], "anthropic")
        self.assertEqual(got["verdict"]["verdict"], "pass")
        self.assertTrue(api.requests, "the judge never called the API")
        call = api.requests[0]
        self.assertEqual(call.path, "/v1/messages")
        self.assertEqual(call.model, MODEL)
        self.assertEqual(call.api_key, KEY)


@unittest.skipUnless(config.JB_JUDGE_PYTHON.is_file(), "JobBench not installed (harness2-setup jb)")
class JobBenchJudgeTests(unittest.TestCase):
    VERDICT = json.dumps(
        {
            "criteria_results": [
                {"index": 0, "passed": True, "reasoning": "mock", "evidence": "report.md"}
            ],
            "rubric_passed": True,
            "overall_reasoning": "mock judge",
        }
    )

    def test_jobbench_judge_grades_through_the_openai_compatible_endpoint(self):
        with MockAnthropic(reply=self.VERDICT) as api, tempfile.TemporaryDirectory() as work:
            # JobBench's own judge.py, launched with the arguments and environment that
            # JobBenchAdapter uses. HARNESS2_JUDGE_BASE_URL stands in for the api.anthropic.com
            # default (covered by the unit tests); the key still comes from ANTHROPIC_API_KEY.
            got = run_in_harness(
                f"""
                import json, subprocess
                from pathlib import Path
                from harness2 import config
                work = Path({work!r})
                (work / "out").mkdir()
                (work / "out" / "report.md").write_text("Revenue grew 12%.", encoding="utf-8")
                rubrics = work / "RUBRICS.json"
                rubrics.write_text(json.dumps(
                    {{"rubrics": [{{"criterion": ["States the revenue growth"]}}]}}
                ), encoding="utf-8")
                details = work / "details.json"
                cmd = [
                    str(config.JB_JUDGE_PYTHON), str(config.jb_repo() / "eval" / "judge.py"),
                    "--output-dir", str(work / "out"), "--rubrics-file", str(rubrics),
                    "--details-file", str(details), "--judge-model", config.JB_JUDGE_MODEL,
                    "--api-base", config.JB_JUDGE_API_BASE, "--max-workers", "1",
                    "--max-retries", "1", "--timeout-per-rubric", "60",
                    "--evaluated-model", "integration",
                ]
                env = {{
                    **config.scrub_env(),
                    "JUDGE_API_KEY": config.JB_JUDGE_API_KEY,
                    "JUDGE_REASONING_EFFORT": config.JB_JUDGE_REASONING_EFFORT,
                }}
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
                assert r.returncode == 0, r.stdout + r.stderr
                print(json.dumps(json.loads(details.read_text(encoding="utf-8"))))
                """,
                harness_env(api, HARNESS2_JUDGE_BASE_URL=f"{api.base_url}/v1/"),
            )
        calls = [r for r in api.requests if r.path == "/v1/chat/completions"]
        self.assertTrue(calls, "the JobBench judge never called the API")
        self.assertEqual(calls[0].model, MODEL)
        self.assertEqual(calls[0].authorization, f"Bearer {KEY}")
        # The Gemini-only reasoning cap is not sent to Anthropic.
        self.assertNotIn("reasoning_effort", calls[0].body)
        self.assertIn('"criteria_passed": 1', json.dumps(got))


@unittest.skipUnless(
    (config.OPENCODE_DIR / "node_modules").is_dir() and config.BUN.is_file(),
    "OpenCode not installed (harness2-setup <benchmark>)",
)
class OpencodeExecutorTests(unittest.TestCase):
    def test_opencode_runs_an_anthropic_model_with_only_its_own_key(self):
        reply = "MOCK-EXECUTOR-DONE"
        with MockAnthropic(reply=reply) as api, tempfile.TemporaryDirectory() as work:
            got = run_in_harness(
                f"""
                import json
                from pathlib import Path
                from harness2 import config
                from harness2.core.proposer import Proposer
                from harness2.core.spec import resolve_channel_model
                # The improver channel exactly as the benchmarks build it.
                spec = resolve_channel_model(None, None, effort="high", timeout=240)
                p = Proposer(spec, audit_dir=Path({work!r}) / "audit", attempts=1)
                env = p.env()
                reply = p.call("Reply with exactly: {reply}", None, "integration")
                print(json.dumps({{
                    "kind": spec.kind,
                    "model": spec.model,
                    "text": reply.text,
                    "kept_key": env.get("ANTHROPIC_API_KEY") == {KEY!r},
                    "leaked": sorted(k for k in ("OPENAI_API_KEY", "GITHUB_TOKEN") if k in env),
                }}))
                """,
                harness_env(
                    api,
                    base_path="/v1",
                    OPENCODE_MODELS_PATH=str(write_catalog(Path(work))),
                    OPENAI_API_KEY="must-not-leak",
                    GITHUB_TOKEN="must-not-leak",
                    HOME=work,
                ),
                timeout=600,
            )
        self.assertEqual(got["kind"], "opencode")
        self.assertEqual(got["model"], f"anthropic/{MODEL}")
        self.assertIn(reply, got["text"])
        self.assertTrue(got["kept_key"])
        self.assertEqual(got["leaked"], [])
        calls = [r for r in api.requests if r.path == "/v1/messages"]
        self.assertTrue(calls, "OpenCode never called the Messages API")
        self.assertTrue(all(r.api_key == KEY for r in calls))
        self.assertIn(MODEL, {r.model for r in calls})


if __name__ == "__main__":
    unittest.main()
