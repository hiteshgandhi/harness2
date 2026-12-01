# Worked examples: why and how this fork works

This fork adds one capability to Harness²: running Claude through the **Anthropic API**
with an API key, instead of only through Google Cloud Vertex AI. This page explains why
that matters and how it works, using anonymised personas and synthetic data. Every
example is backed by a test you can run yourself, with no account, no network and no
real key:

```bash
python -m pytest tests/test_scenarios.py -v
```

## Why: who the upstream setup leaves out

Upstream Harness² sends every model call through Vertex AI. That works well inside
Google Cloud, but it means a Claude user needs a Google Cloud project, billing, a
`gcloud` login and Claude enabled in Vertex's Model Garden, even if they already have
an Anthropic key. This fork removes that requirement for the LAB and JobBench
benchmarks while leaving every existing setup unchanged.

| Persona | Situation | What happens | Test |
|---|---|---|---|
| Researcher A | Has an Anthropic key, no Google Cloud account | Ready to run; both graders use the Anthropic API | `test_a_researcher_with_only_an_anthropic_key_is_ready_to_run` |
| Team B | Already runs Gemini on Vertex; wants Claude as judge | Mixes freely: Gemini executor, Claude judge | `test_a_team_can_keep_gemini_and_judge_with_claude` |
| User C | Upgrades with an old `.env` | No change: a bare `claude-…` judge still means Vertex | `test_an_existing_vertex_user_sees_no_change` |

## How it protects you

| Persona | Situation | What happens | Test |
|---|---|---|---|
| User D | Sets Claude models but forgets the key | Stopped before any paid call, told which settings need it | `test_a_forgotten_key_stops_the_run_before_any_paid_call` |
| User E | Shell also holds GitHub, AWS and OpenAI tokens | The agent receives only the Anthropic key | `test_the_agent_only_receives_the_one_key_it_needs` |
| Everyone | Contributes to this repository | A test fails if any tracked file contains a real-format key | `test_no_real_looking_credential_is_committed_anywhere` |

What User D sees from `harness2-check`:

```text
FAIL: ANTHROPIC_API_KEY is required for the anthropic/ models in HARNESS2_SOLVER_MODEL, HARNESS2_IMPROVER_MODEL, HARNESS2_JUDGE_MODEL; set it in .env or the shell (see .env.example)
Setup incomplete: 1 issue(s). See docs/BENCHMARKS.md.
```

Your key belongs only in `.env`, which git ignores. Nothing in harness2 prints it, and
`scripts/check_anthropic.py` reports only model names and OK or FAIL.

## How a request travels

The `anthropic/` prefix on a model id is the only switch. Each role then reaches the
Anthropic API through the client it already uses:

```mermaid
flowchart LR
    env[".env<br/>anthropic/&lt;model&gt;<br/>ANTHROPIC_API_KEY"] --> cfg["harness2/config.py<br/>routing + validation"]
    cfg --> exe["Executor (OpenCode)"]
    cfg --> imp["Improver (OpenCode)"]
    cfg --> lab["LAB judge<br/>Anthropic Python SDK"]
    cfg --> jb["JobBench judge<br/>OpenAI-compatible client"]
    exe --> msg["api.anthropic.com<br/>/v1/messages"]
    imp --> msg
    lab --> msg
    jb --> oai["api.anthropic.com<br/>/v1/chat/completions"]
```

Before each subprocess starts, harness2 removes every credential except the one that
role needs (`config.scrub_env`, `config.provider_keys`).

`tests/test_anthropic_direct_integration.py` runs these exact paths against a local
fake of the Anthropic API (`tests/mock_anthropic.py`). Each test checks the endpoint,
model id and key that arrived, and that no other credential leaked.

## How Harness² improves an agent: a walkthrough

The offline demo shows the method itself on two synthetic ledgers, with scripted
editors in place of a model. Run it yourself with
`harness2-demo --output runs/demo --k 1 --mode parallel`; the tests in
`HowHarness2ImprovesAnAgent` check each step below.

**1. The starting harness has a bug.** Its helper script sums only positive amounts,
so every credit in the ledger is silently dropped:

```python
total = sum((amount for amount in amounts if amount > 0), Decimal(0))
```

**2. Base runs show the wrong total.** The agent runs the task with the unmodified
harness, and its trajectory records the result.

**3. Two kinds of edits are proposed and probed.** An *INV* edit (how the agent works)
removes the filter; a *DOM* edit (what a practitioner knows) is proposed separately.
Each candidate is run once on the same task.

**4. One harness is composed.** The run whose signed total matches the source ledger
is adopted, and the script becomes:

```python
total = sum((amount for amount in amounts), Decimal(0))
```

**5. A lesson is filed for the next task.** The library record from the demo
(`library/k1/agg/accounting/harnesses/ledger-1/EXPERIENCE.md`):

```text
component: scripts/summarize.py
change: dropped the positive-only filter from the amount sum
observed: the probe total included the credits the base run omitted
verdict: helped

- cue: When a ledger includes credits and debits
- lesson: Include both signs when summing in scripts/summarize.py.
- confidence: high for this observed arithmetic contrast
```

**6. The second ledger starts from that library**, so the fix and the lesson carry
over without being rediscovered.

With real models, the same loop runs with Claude as executor, improver or judge once
the `anthropic/` settings above are in `.env` ([docs/ANTHROPIC.md](../docs/ANTHROPIC.md)).

## About the data on this page

All personas are fictional, the ledgers are the demo's synthetic CSV files, and every
key in the tests is an obviously fake placeholder such as
`fake-anthropic-key-for-examples`. No real accounts, people, keys or run outputs are
included.
