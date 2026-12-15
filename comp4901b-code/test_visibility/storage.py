import fcntl
import json
import os
from contextlib import contextmanager
from tempfile import NamedTemporaryFile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, path)
        finally:
            if os.path.exists(file.name):
                os.unlink(file.name)


@contextmanager
def lock_directory(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another command is writing to {directory}") from error
        yield


class CostLedger:
    def __init__(self, path, config):
        self.path = path
        self.config = config
        self.calls = read_json(path) if path.exists() else []

    def reserve(self, input_tokens):
        cost = self.estimate(input_tokens, 0, self.config.max_output_tokens)
        total = sum(call["estimated_usd"] for call in self.calls)
        if total + cost > self.config.cost_limit_usd:
            raise RuntimeError(f"API cost cap would be exceeded (current estimate: ${total:.4f})")
        call_id = len(self.calls)
        self.calls.append({"status": "reserved", "estimated_usd": cost})
        write_json(self.path, self.calls)
        return call_id

    def estimate(self, input_tokens, cached, output_tokens):
        return (
            (input_tokens - cached) * self.config.input_usd_per_million
            + cached * self.config.cached_input_usd_per_million
            + output_tokens * self.config.output_usd_per_million
        ) / 1_000_000

    def settle(self, call_id, usage):
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
        cost = self.estimate(usage["input_tokens"], cached, usage["output_tokens"])
        self.calls[call_id] = {"status": "settled", "estimated_usd": cost, "usage": usage}
        write_json(self.path, self.calls)

    def release(self, call_id):
        self.calls[call_id] = {"status": "rejected", "estimated_usd": 0}
        write_json(self.path, self.calls)
