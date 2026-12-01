#!/usr/bin/env python3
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

"""Make one tiny live call per configured `anthropic/` model before a paid run.

`harness2-check` verifies installation offline and never calls a model. This script closes
that gap for the direct Anthropic API (docs/ANTHROPIC.md): for each distinct `anthropic/`
model in HARNESS2_SOLVER_MODEL, HARNESS2_IMPROVER_MODEL and HARNESS2_JUDGE_MODEL it sends a
16-token Messages API request, and for a JobBench judge it also calls the OpenAI-compatible
endpoint the JobBench grader uses. The cost is a fraction of a cent.

    python scripts/check_anthropic.py

Exit status is 0 when every call succeeds, 1 otherwise. The API key is never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness2 import config  # noqa: E402  (needs the repository root on sys.path)

TIMEOUT_S = 60


def _post(url: str, headers: dict[str, str], payload: dict) -> dict:
    """POST `payload` as JSON and return the decoded reply; raises RuntimeError on failure."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"cannot reach {url}: {exc}") from None


def check_messages(base_url: str, key: str, model: str) -> None:
    """The Messages API, as used by OpenCode (executor, improver) and the LAB judge."""
    reply = _post(
        f"{base_url.rstrip('/')}/messages",
        {"x-api-key": key, "anthropic-version": "2023-06-01"},
        {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "Say OK."}]},
    )
    if reply.get("type") != "message":
        raise RuntimeError(f"unexpected reply: {str(reply)[:200]}")


def check_openai_compatible(base_url: str, key: str, model: str) -> None:
    """Anthropic's OpenAI-compatible endpoint, as used by the JobBench judge."""
    reply = _post(
        f"{base_url.rstrip('/')}/chat/completions",
        {"authorization": f"Bearer {key}"},
        {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "Say OK."}]},
    )
    if not reply.get("choices"):
        raise RuntimeError(f"unexpected reply: {str(reply)[:200]}")


def planned_checks() -> list[tuple[str, str, str]]:
    """(label, API, model id) for every distinct anthropic/ model in the configuration."""
    roles = (
        ("executor", config.SOLVER_MODEL_OC),
        ("improver", config.IMPROVER_MODEL),
        ("judge", config.JUDGE_MODEL),
    )
    checks, seen = [], set()
    for role, model in roles:
        if not config.is_direct_anthropic(model):
            continue
        bare = model.removeprefix(config.ANTHROPIC_PREFIX)
        if bare not in seen:
            seen.add(bare)
            checks.append((role, "messages", bare))
        if role == "judge":
            checks.append(("JobBench judge", "openai-compatible", bare))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base-url",
        default=config.ANTHROPIC_API_URL,
        help="API root including /v1 (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    checks = planned_checks()
    if not checks:
        print("No anthropic/ models configured; nothing to check (see docs/ANTHROPIC.md).")
        return 0
    key = config.env("ANTHROPIC_API_KEY", "")
    if not key:
        print("FAIL: ANTHROPIC_API_KEY is not set (in .env or the shell).")
        return 1

    failed = 0
    for label, api, model in checks:
        run = check_messages if api == "messages" else check_openai_compatible
        try:
            run(args.base_url, key, model)
            print(f"OK    {label:<15} {api:<18} {model}")
        except RuntimeError as exc:
            failed += 1
            print(f"FAIL  {label:<15} {api:<18} {model}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
