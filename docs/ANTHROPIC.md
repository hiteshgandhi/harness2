# Using Claude through the Anthropic API (no Vertex AI)

The default configuration runs every model through Google Cloud Vertex AI. This guide
runs Harness² with Claude models from the Anthropic API instead, authenticated by an
`ANTHROPIC_API_KEY`. No Google Cloud project, `gcloud` login or Vertex quota is needed
for the roles you move to Anthropic.

## What runs where

| Role | Setting | Value for Anthropic | Served by |
|---|---|---|---|
| Executor | `HARNESS2_SOLVER_MODEL` | `anthropic/<model id>` | OpenCode's built-in Anthropic provider |
| Improver | `HARNESS2_IMPROVER_MODEL` | `anthropic/<model id>` | OpenCode's built-in Anthropic provider |
| Judge (LAB) | `HARNESS2_JUDGE_MODEL` | `anthropic/<model id>` | LAB's judge, direct Anthropic client |
| Judge (JobBench) | `HARNESS2_JUDGE_MODEL` | `anthropic/<model id>` | Anthropic's OpenAI-compatible endpoint |

Each role is independent: you can, for example, keep a Vertex Gemini executor and judge
with Claude. `ANTHROPIC_API_KEY` is required only when at least one role uses an
`anthropic/` model, and `GOOGLE_CLOUD_PROJECT` only when one uses Vertex.

The `anthropic/` prefix is what selects the direct API. A **bare** judge id such as
`claude-sonnet-5-5` keeps its existing meaning, Claude on Vertex AI, so existing `.env`
files behave exactly as before.

### Supported benchmarks

| Benchmark | Anthropic-only setup |
|---|---|
| LAB | Supported |
| JobBench | Supported |
| WorkBuddy-Bench | Not supported: its setup generates Vertex Gemini routes (`harness2-setup wb` explains) |

Only the default **OpenCode** executor is covered. The Codex executor talks to a
Responses API endpoint through `harness2-bridge`, which serves Vertex AI.

## Setup

1. Install Harness² and your benchmark as in the [setup guide](SETUP.md). The Google
   Cloud CLI is not needed for an Anthropic-only setup.

2. Create an API key in the [Claude Console](https://console.anthropic.com/) and put
   it in `.env` together with the models. Use any Claude model id your account can
   call; the examples below use `claude-sonnet-5-5` and `claude-opus-5-5`.

   ```bash
   ANTHROPIC_API_KEY=sk-ant-...
   HARNESS2_SOLVER_MODEL=anthropic/claude-sonnet-5-5
   HARNESS2_IMPROVER_MODEL=anthropic/claude-opus-5-5
   HARNESS2_JUDGE_MODEL=anthropic/claude-sonnet-5-5
   ```

   Leave `GOOGLE_CLOUD_PROJECT` empty. `.env` is git-ignored; never commit your key.

3. Check the installation (offline; no model is called):

   ```bash
   harness2-check --bench lab
   ```

   A missing key fails here, before any rollout is paid for:

   ```text
   FAIL: ANTHROPIC_API_KEY is required for the anthropic/ models in HARNESS2_SOLVER_MODEL, ...
   ```

4. Check that the key can call each configured model (a few tokens per model):

   ```bash
   python scripts/check_anthropic.py
   ```

   ```text
   OK    executor        messages           claude-sonnet-5-5
   OK    improver        messages           claude-opus-5-5
   OK    JobBench judge  openai-compatible  claude-sonnet-5-5
   ```

5. Run one small task, as in the [README](../README.md#run-a-benchmark):

   ```bash
   harness2 --bench lab --k 1 --mode parallel \
     --only-domains antitrust-competition --max-tasks 1
   harness2-judge --bench lab --k 1 --mode parallel
   harness2-report --bench lab --k 1 --mode parallel
   ```

Model-backed runs are billed to your Anthropic account. A Harness² step runs the executor
several times per task, plus improver sessions and judging, so start with one task.

## Notes and limits

- **Model ids.** OpenCode resolves `anthropic/<id>` against its model catalogue
  (models.dev). An id missing from the catalogue fails when OpenCode starts. On an
  offline or restricted network, point `OPENCODE_MODELS_PATH` at a saved copy of
  `https://models.dev/api.json`.
- **`ANTHROPIC_BASE_URL`.** Leave it unset to use `api.anthropic.com`. If you route
  through a gateway, note that clients disagree on the format: OpenCode expects the
  URL to include `/v1`, while the Anthropic Python SDK used by the LAB judge appends
  `/v1` itself. A single value cannot satisfy both, so prefer the default endpoint.
- **JobBench judge endpoint.** The judge defaults to `https://api.anthropic.com/v1/`
  with `ANTHROPIC_API_KEY`. `HARNESS2_JUDGE_BASE_URL` and `HARNESS2_JUDGE_API_KEY`
  still override both. The Gemini-specific `reasoning_effort` cap is not sent.
  JobBench requests up to 65,536 output tokens per rubric; if your judge model's
  output limit is lower, set `JUDGE_MAX_COMPLETION_TOKENS` in the shell or `.env`.
- **Credentials stay scoped.** As for every provider, each subprocess keeps only the
  key its own model call needs (`config.provider_keys`, `SCRUB_ENV`).

## How this path is tested

`tests/test_anthropic_direct.py` checks the configuration routing and validation
without network access. `tests/test_anthropic_direct_integration.py` runs the
installed LAB judge, JobBench judge and OpenCode executor through harness2's own
launch code against `tests/mock_anthropic.py`, a local stand-in for the Anthropic
API, and asserts that each request reaches the right endpoint with the right model
id and key. Each integration test is skipped when its benchmark is not installed.

```bash
python -m pytest tests/test_anthropic_direct.py tests/test_anthropic_direct_integration.py
```

The mock proves the wiring, not the remote service; `scripts/check_anthropic.py` is
the check against the real API with your key.
