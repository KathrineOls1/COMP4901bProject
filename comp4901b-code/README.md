# Coding-agent test visibility

This runner compares feedback-only and visible, protected development tests.
Both conditions receive exactly one `PASS` or `FAIL` per requested development
check. Only the visible condition receives the development inputs and expected
outputs. Both submit Python programs; the model gets no shell or evaluator access.

## Recalculate the report results

From the repository root, enter the code directory and run:

```sh
cd comp4901b-code
python3 -m test_visibility --provider gemini summarize pilot
python3 -m test_visibility --provider gemini summarize main
```

These commands read the saved runs in `runs/gemini/`. They work offline
with Python 3.11+ and need neither Docker nor an API key. The main summary
should show 36 of 45 held-out passes in each condition.

## Setup and local verification

Use macOS or Linux with Python 3.11+ and a running local Docker engine. There are
no third-party Python packages. Run these commands from this directory:

```sh
docker pull python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
python3 -m test_visibility fetch
python3 -m test_visibility smoke
python3 -m test_visibility validate
```

`fetch` downloads and verifies the pinned `test6.jsonl` shard (~134 MB) of
[LiveCodeBench `release_v6`](https://huggingface.co/datasets/livecodebench/code_generation_lite).
It is cached locally and is not included with the code. The task IDs,
seed, and model settings are in `experiment.json`. `smoke` uses a scripted
agent to test fixture visibility, binary feedback, and final scoring.
`validate` checks an independent reference implementation against all selected
cases for each of the 18 tasks. Neither command calls the API.

Development and held-out cases come from the benchmark's private case pool.
The script excludes public statement examples and deduplicates inputs before
selecting four short development cases and ten held-out cases per task. Two
of the held-out cases are the largest remaining eligible cases. Held-out
cases are withheld from the agent during the run; the underlying dataset is public.

The trusted scorer compares outputs outside the container. Each execution has
a fresh unprivileged, network-disabled container with only the submitted
program mounted read-only, and receives only the current case's input. Final
development and held-out scores always come from new executions of the final
submission. The scorer compares whitespace-delimited tokens and accepts
case-insensitive answers only where the statement allows them.

## Optional Gemini live smoke test

Get a [Gemini Developer API key from Google AI Studio](https://aistudio.google.com/api-keys)
and set `GEMINI_API_KEY` in your shell. Use a free-tier project if you want to
avoid charges. With Docker and the image from the setup step above:

```sh
python3 gemini_smoke.py
```

This uses `gemini-3.5-flash-lite` on one synthetic task in both conditions,
with at most four API calls. It prints the scores without writing experiment
results. The LiveCodeBench download and an OpenAI key are unnecessary for this
check.

## Run the experiment

### Gemini

With `GEMINI_API_KEY` set, use the same model as the live smoke test on the
real LiveCodeBench tasks:

```sh
python3 -m test_visibility --provider gemini --out runs/gemini-rerun validate
python3 -m test_visibility --provider gemini --out runs/gemini-rerun run pilot
python3 -m test_visibility --provider gemini --out runs/gemini-rerun summarize pilot
python3 -m test_visibility --provider gemini --out runs/gemini-rerun run main
python3 -m test_visibility --provider gemini --out runs/gemini-rerun summarize main
python3 -m test_visibility --provider gemini --out runs/gemini-rerun audit main
```

The six pilot runs and 90 main runs use `gemini-3.5-flash-lite` with
`minimal` thinking in both conditions. Results are saved in `runs/gemini`.
The runner records the model version and token usage returned by Google.
Cost estimates are paid-tier equivalents; with a free-tier project,
requests within its quota are free. If Gemini returns HTTP 429, retry the
same command after quota is available. The runner resumes at the last
saved action.

### OpenAI

Set `OPENAI_API_KEY` in your shell environment. The default snapshot is
`gpt-5.4-mini-2026-03-17` on the OpenAI Responses API, with reasoning effort
`none`. The pilot makes six runs (three tasks × two conditions × one repeat).
The main experiment makes 90 (15 × two × three), with up to six development
checks per run.

```sh
python3 -m test_visibility run pilot
python3 -m test_visibility summarize pilot
python3 -m test_visibility run main
python3 -m test_visibility summarize main
```

For either provider, use `--out PATH` **before** the subcommand to choose a
different results directory. The OpenAI default is `runs/experiment`. Keep
the same output directory across commands. The validation manifest locks
the code, settings, provider, source data revision, and Docker runtime for
that directory. Use a new output directory for a fresh run so the
original experiment records are preserved. The seed controls case selection,
run order, and bootstrapping; the API calls are independent and are not seeded.

Runs save timestamps, exact model inputs and actions, suite scores, model
version, and token usage. The runner enforces a $10 **estimated** API budget
across pilot and main in the same directory. Requests are reserved before
sending and settled against provider token usage. An interrupted request
may retain its reservation. If interrupted after the final action is
saved, the runner resumes with fresh scoring of the saved submission.

`summarize` compares the fraction of runs passing all held-out cases,
averaging repeats within each task. It shows the visible-minus-feedback-only
difference and a task-level bootstrap interval. Partial summaries use only
tasks with every planned repeat completed in both conditions for the paired
estimates.

## Failure analysis

The two case-study records and their technical assessment are in
`runs/gemini/main/reviews/`. Each record includes the problem statement,
submitted code, development cases, and the saved actions. The technical
assessment is in `review.csv`. The audit command also supports a separate
two-reviewer workflow. The saved assessment represents one review.
