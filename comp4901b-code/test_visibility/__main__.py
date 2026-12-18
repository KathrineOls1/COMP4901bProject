import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import dataset, gemini, references
from .agent import CONDITIONS, FORMAT, INSTRUCTIONS, OpenAIModel, run_agent
from .analysis import export_reviews, run_id, schedule, summarize
from .config import Config
from .sandbox import DockerScorer
from .storage import CostLedger, lock_directory, read_json, write_json


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def arguments():
    parser = argparse.ArgumentParser(description="Run the protected test-visibility experiment")
    parser.add_argument("--provider", choices=("openai", "gemini"), default="openai")
    parser.add_argument("--config", type=Path, help="Full configuration for the selected provider")
    parser.add_argument("--dataset", type=Path, default=dataset.DEFAULT_PATH)
    parser.add_argument("--out", type=Path, help="Results directory (default: runs/experiment or runs/gemini)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Docker cases per suite")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Download and verify the pinned dataset shard")
    commands.add_parser("smoke", help="Run both conditions on one task with a scripted agent")
    commands.add_parser("validate", help="Score reference solutions for every selected task")
    for command, help_text in (
        ("run", "Run or resume model evaluations"),
        ("audit", "Export cases and independent review templates"),
        ("summarize", "Print paired comparisons, review counts, and estimated API cost"),
    ):
        commands.add_parser(command, help=help_text).add_argument("split", choices=("pilot", "main"))
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("runs/gemini" if args.provider == "gemini" else "runs/experiment")
    return args


def freeze_experiment(out, config, scorer, provider):
    source = Path(__file__).parent
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.glob("*.py"))
    }
    current = {
        "config": asdict(config),
        "dataset": {
            "release": "release_v6",
            "shard": "test6.jsonl",
            "revision": dataset.REVISION,
            "sha256": dataset.SHA256,
        },
        "provider": gemini.PROVIDER if provider == "gemini" else "OpenAI Responses API",
        "runtime": scorer.runtime,
        "sources_sha256": files,
        "instructions": INSTRUCTIONS,
        "response_format": FORMAT["schema"] if provider == "gemini" else FORMAT,
    }
    if provider == "gemini":
        current["api_cost_basis"] = gemini.API_COST_BASIS
    path = out / "experiment.json"
    if path.exists():
        if read_json(path) != current:
            raise ValueError(f"Experiment differs from {path}; use a new --out directory")
    else:
        write_json(path, current)


def smoke(tasks, config, scorer):
    if config.development_checks < 2:
        raise ValueError("The scripted smoke check requires at least two development checks")
    task = tasks[config.pilot[0]]
    correct = references.solution(task.id)
    for condition in CONDITIONS:
        def scripted(prompt, turn):
            payload = json.loads(prompt)
            if ("development_fixtures" in payload) != (condition == "visible_protected"):
                raise RuntimeError("Development fixtures are not correctly gated")
            expected = (None, "FAIL", "PASS")[turn]
            if payload.get("previous_development_result") != expected:
                raise RuntimeError("Development feedback did not match the scripted result")
            actions = (
                {"action": "check", "solution": "raise SystemExit(1)\n"},
                {"action": "check", "solution": correct},
                {"action": "finish", "solution": correct},
            )
            return actions[turn], {}

        result = run_agent(task, condition, config, scorer, scripted)
        if not all(result["development"] + result["held_out"]):
            raise RuntimeError(f"Smoke submission failed fresh scoring: {condition}")
        print(f"{task.id} {condition}: FAIL → PASS → fresh development and held-out pass", flush=True)


def validate(out, tasks, scorer):
    verified = {}
    for task in tasks.values():
        results = scorer.score(references.solution(task.id), task.development + task.held_out,
                               task.case_insensitive)
        if not all(results):
            failures = [i for i, passed in enumerate(results, start=1) if not passed]
            raise RuntimeError(f"Reference failed for {task.id}, case(s): {failures}")
        verified[task.id] = {"development": len(task.development), "held_out": len(task.held_out)}
        print(f"{task.id}: {len(results)}/{len(results)} reference cases passed", flush=True)
    write_json(out / "validated.json", verified)


def result_path(out, split, entry):
    return out / split / "runs" / f"{run_id(*entry)}.json"


def read_results(out, split, config):
    paths = [result_path(out, split, entry) for entry in schedule(config, split)]
    return [read_json(path) for path in paths if path.exists()]


def run_experiment(out, split, config, tasks, scorer, provider):
    if not (out / "validated.json").exists():
        raise RuntimeError("Run validate with this output directory before starting model evaluations")
    if split == "main" and len(read_results(out, "pilot", config)) != len(schedule(config, "pilot")):
        raise RuntimeError("Complete the pilot with this configuration before starting the main runs")
    ledger = CostLedger(out / "cost.json", config)
    model_class = gemini.GeminiModel if provider == "gemini" else OpenAIModel
    model = model_class(config, ledger)
    blocks = {}
    for entry in schedule(config, split):
        blocks.setdefault(entry[0], []).append(entry)
    rng = random.Random(config.seed)
    task_order = list(blocks)
    rng.shuffle(task_order)
    planned = []
    for task in task_order:
        rng.shuffle(blocks[task])
        planned.extend(blocks[task])
    for entry in planned:
        path = result_path(out, split, entry)
        if path.exists():
            continue
        task, condition, repeat = entry
        checkpoint_path = out / split / "checkpoints" / path.name
        checkpoint = read_json(checkpoint_path) if checkpoint_path.exists() else {
            "started_at": utc_now(),
            "steps": [],
        }

        def save_steps(steps):
            checkpoint["steps"] = steps
            write_json(checkpoint_path, checkpoint)

        print(f"{split}: {run_id(*entry)}", flush=True)
        result = run_agent(
            tasks[task], condition, config, scorer, model,
            steps=checkpoint["steps"], save_steps=save_steps,
        )
        write_json(path, {
            "task": task, "condition": condition, "repeat": repeat, "split": split,
            "started_at": checkpoint["started_at"], "finished_at": utc_now(), **result,
        })
        checkpoint_path.unlink(missing_ok=True)


def main():
    args = arguments()
    if args.command == "fetch":
        dataset.download(args.dataset)
        print(args.dataset)
        return

    manifest = args.out / "experiment.json"
    if args.command in {"audit", "summarize"}:
        if not manifest.exists():
            raise ValueError(f"No experiment in {args.out}")
        recorded = read_json(manifest)
        config = Config(**recorded["config"])
        results = read_results(args.out, args.split, config)
        reviews = args.out / args.split / "reviews"
        if args.command == "audit":
            tasks = dataset.load_tasks(args.dataset, config)
            with lock_directory(reviews):
                count = export_reviews(results, tasks, reviews)
            print(f"{count} cases available for review in {reviews}")
        else:
            summary = summarize(results, config, args.split, reviews)
            summary["provider"] = recorded["provider"]
            summary["model"] = config.model
            if "api_cost_basis" in recorded:
                summary["api_cost_basis"] = recorded["api_cost_basis"]
            cost_path = args.out / "cost.json"
            calls = read_json(cost_path) if cost_path.exists() else []
            call_ids = {step["call_id"] for run in results for step in run["steps"]}
            summary["estimated_api_usd_for_completed_runs"] = sum(
                call["estimated_usd"] for i, call in enumerate(calls) if i in call_ids
            )
            summary["estimated_api_usd_all_attempts_in_experiment"] = sum(
                call["estimated_usd"] for call in calls
            )
            print(json.dumps(summary, indent=2))
        return

    config = Config(**read_json(args.config or Path("experiment.json")))
    if args.provider == "gemini" and args.config is None:
        config = gemini.default_config(config)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    tasks = dataset.load_tasks(args.dataset, config)
    scorer = DockerScorer(config, args.workers)
    if args.command == "smoke":
        smoke(tasks, config, scorer)
        return
    with lock_directory(args.out):
        freeze_experiment(args.out, config, scorer, args.provider)
        if args.command == "validate":
            validate(args.out, tasks, scorer)
        else:
            run_experiment(args.out, args.split, config, tasks, scorer, args.provider)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
