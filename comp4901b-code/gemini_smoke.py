"""Try the agent and Docker scorer with a Gemini Developer API key."""

import sys
from dataclasses import replace
from pathlib import Path

from test_visibility.agent import CONDITIONS, run_agent
from test_visibility.config import Config
from test_visibility.dataset import Case, Task
from test_visibility.gemini import GeminiModel, default_config
from test_visibility.sandbox import DockerScorer
from test_visibility.storage import read_json


TASK = Task(
    id="smoke-square-sum",
    statement="Read two space-separated integers a and b from stdin. Print (a + b) squared.",
    difficulty="easy",
    case_insensitive=False,
    development=(Case("2 3", "25"), Case("-2 2", "0")),
    held_out=(Case("-6 1", "25"), Case("14 3", "289")),
)


def main():
    config = Config(**read_json(Path(__file__).with_name("experiment.json")))
    config = replace(default_config(config), development_checks=1)
    generate = GeminiModel(config)
    scorer = DockerScorer(config, workers=2)

    for condition in CONDITIONS:
        result = run_agent(TASK, condition, config, scorer, generate)
        development = result["development"]
        held_out = result["held_out"]
        model = result["steps"][-1]["model"]
        print(f"{model} {condition}: development {sum(development)}/{len(development)}, "
              f"held-out {sum(held_out)}/{len(held_out)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
