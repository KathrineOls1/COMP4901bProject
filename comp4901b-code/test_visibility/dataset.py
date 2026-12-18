import base64
import hashlib
import json
import pickletools
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
URL = f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{REVISION}/test6.jsonl"
DEFAULT_PATH = Path(".cache/livecodebench-test6.jsonl")
MAX_CASE_BYTES = 512 * 1024


@dataclass(frozen=True)
class Case:
    input: str
    output: str

    @property
    def size(self):
        return len(self.input.encode()) + len(self.output.encode())


@dataclass(frozen=True)
class Task:
    id: str
    statement: str
    difficulty: str
    case_insensitive: bool
    development: tuple[Case, ...]
    held_out: tuple[Case, ...]


def verify_file(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError(f"{path} does not match the pinned LiveCodeBench shard")


def download(path):
    if path.exists():
        verify_file(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as destination:
        temporary = Path(destination.name)
        try:
            with urlopen(URL, timeout=90) as response:
                shutil.copyfileobj(response, destination)
            destination.flush()
            verify_file(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def decode_cases(raw):
    if raw.lstrip().startswith("["):
        return json.loads(raw)
    encoded = zlib.decompress(base64.b64decode(raw, validate=True))
    strings = []
    for opcode, value, _ in pickletools.genops(encoded):
        if opcode.name in {"BINUNICODE", "BINUNICODE8", "SHORT_BINUNICODE"}:
            strings.append(value)
        elif opcode.name not in {"PROTO", "FRAME", "MEMOIZE", "STOP"}:
            raise ValueError(f"Unexpected opcode in benchmark data: {opcode.name}")
    if len(strings) != 1:
        raise ValueError("Expected a single JSON string in benchmark data")
    return json.loads(strings[0])


def load_tasks(path, config):
    verify_file(path)
    ids = set(config.pilot + config.main)
    tasks = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["platform"] == "atcoder" and row["question_id"] in ids:
                task = split_task(row, config)
                if task.id in tasks:
                    raise ValueError(f"Duplicate task: {task.id}")
                tasks[task.id] = task
    if missing := ids - tasks.keys():
        raise ValueError(f"Missing benchmark tasks: {', '.join(sorted(missing))}")
    return tasks


def split_task(row, config):
    task_id = row["question_id"]
    statement = row["question_content"].replace("\r\n", "\n")
    examples = {tuple(case["input"].split()) for case in decode_cases(row["public_test_cases"])}
    unique = {}
    for fixture in decode_cases(row["private_test_cases"]):
        case = Case(fixture["input"], fixture["output"])
        key = tuple(case.input.split())
        if fixture["testtype"] != "stdin":
            raise ValueError(f"Non-stdin case in {task_id}")
        if key not in examples and case.size <= MAX_CASE_BYTES:
            previous = unique.setdefault(key, case)
            if previous.output.split() != case.output.split():
                raise ValueError(f"Inconsistent expected output in {task_id}")

    def order(case):
        return hashlib.sha256(f"{config.seed}:{task_id}:{case.input}".encode()).digest()

    candidates = sorted(unique.values(), key=order)
    development = [case for case in candidates if case.size <= 512][:config.development_cases]
    excluded = set(development)
    remaining = [case for case in candidates if case not in excluded]
    largest_count = min(2, config.held_out_cases)
    largest = sorted(remaining, key=lambda case: -case.size)[:largest_count]
    largest_set = set(largest)
    held_out = largest + [case for case in remaining if case not in largest_set][
        :config.held_out_cases - largest_count
    ]
    if len(development) != config.development_cases or len(held_out) != config.held_out_cases:
        raise ValueError(f"Not enough disjoint cases for {task_id}")
    return Task(task_id, statement, row["difficulty"], "case-insensitive" in statement.lower(),
                tuple(development), tuple(held_out))
