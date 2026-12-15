import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


CONTAINER_COMMAND = """
timeout --signal=KILL "$1" python3 -I -B /submission/solution.py > /tmp/stdout 2>/dev/null || exit 1
cat /tmp/stdout
"""


class DockerScorer:
    def __init__(self, config, workers):
        self.image = config.image
        self.seconds = config.case_seconds
        self.workers = workers
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", self.image],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Docker or the pinned image is unavailable. Run docker pull {self.image}")
        self.runtime = result.stdout.strip()

    def score(self, solution, cases, case_insensitive=False):
        if not solution:
            return [False] * len(cases)
        with TemporaryDirectory(prefix="test-visibility-") as directory:
            folder = Path(directory).resolve()
            folder.chmod(0o755)
            (folder / "solution.py").write_text(solution, encoding="utf-8")
            (folder / "solution.py").chmod(0o644)
            with ThreadPoolExecutor(max_workers=self.workers) as workers:
                results = list(workers.map(lambda case: self.run_case(folder, case), cases))
        return [matches(stdout, case.output, case_insensitive) for stdout, case in zip(results, cases)]

    def run_case(self, folder, case):
        name = f"test-visibility-{uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--name", name, "--pull", "never", "--init",
            "--interactive", "--network", "none", "--log-driver", "none",
            "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--mount", f"type=bind,source={folder},target=/submission,readonly",
            "--user", "65534:65534", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "32",
            "--cpus", "1", "--memory", "256m", "--memory-swap", "256m",
            "--ulimit", "fsize=1048576:1048576", "--ulimit", "core=0:0",
            self.image, "/bin/sh", "-c", CONTAINER_COMMAND, "score", str(self.seconds),
        ]
        input_data = case.input.encode()
        if not input_data.endswith(b"\n"):
            input_data += b"\n"
        try:
            result = subprocess.run(
                command, input=input_data, capture_output=True,
                timeout=self.seconds + 30,
            )
        except subprocess.TimeoutExpired as error:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            raise RuntimeError("Docker did not complete scoring within the outer deadline") from error
        if result.returncode == 0:
            return result.stdout
        if result.returncode == 1:
            return None
        detail = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Docker scoring error ({result.returncode}): {detail}")


def matches(actual, expected, case_insensitive):
    if actual is None:
        return False
    target = expected.encode()
    if case_insensitive:
        actual, target = actual.lower(), target.lower()
    return actual.split() == target.split()
