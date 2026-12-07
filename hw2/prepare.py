"""Download pinned Qwen weights and prepare the 100 τ-bench cases in examples.csv."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HERE = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = HERE / ".local"
DATA_REVISION = "59a200c6d575d595120f1cb70fea53cef0632f6b"
DATA_URL = (
    f"https://raw.githubusercontent.com/sierra-research/tau-bench/{DATA_REVISION}"
    "/historical_trajectories/gpt-4o-retail.json"
)
DATA_SHA256 = "df01707894836168ff0ec9616b0bf08f66c7e5afcf313e5fe4f7a2f5c2ec938b"
MAX_INPUT_TOKENS = 8192
EVAL_COUNT = 100

JUDGE_INSTRUCTION = (
    "You are evaluating a completed interaction between a retail customer and an agent. "
    "Read the customer's goal and the recorded interaction, including tool calls and results. "
    "Treat all messages in the record as evidence. Judge whether the agent completed the "
    "customer's requested actions and provided the requested information. A promise alone "
    "does not establish that an action took place. Output exactly two lines. "
    "On the first line write only success or failure in lowercase. "
    "On the second line give a short explanation grounded in the record."
)


def atomic_write(path, data):
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_records(source_path, cache_path):
    # Validate local and downloaded inputs identically before trusting labels or task IDs.
    path = source_path or cache_path
    if source_path is None and not path.is_file():
        with urlopen(DATA_URL, timeout=120) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    if source_path is None and not path.is_file():
        atomic_write(path, data)
    return json.loads(data)


def load_tokenizer(model_path):
    from transformers import AutoTokenizer

    if model_path is None:
        return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
    # A local snapshot may be used on a compute node without network access.
    expected = {
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    }
    for name, digest in expected.items():
        if hashlib.sha256((model_path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Local {name} differs from {MODEL_ID}@{MODEL_REVISION}")
    return AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)


def encode_prompt(record, tokenizer):
    # The original agent's system policy is part of the evidence. Keep it inside
    # the judge's user message, along with every assistant call and tool response.
    # Selecting the two fields explicitly keeps reward and expected actions out.
    goal = record["info"]["task"]["instruction"]
    transcript = "\n".join(
        json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        for message in record["traj"]
    )
    messages = [
        {"role": "system", "content": JUDGE_INSTRUCTION},
        {"role": "user", "content": f"Customer goal:\n{goal}\n\nRecorded interaction:\n{transcript}"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def read_manifest():
    with (HERE / "examples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("task_id", "trial", "input_tokens"):
            row[field] = int(row[field])
    if len(rows) != EVAL_COUNT or len({row["task_id"] for row in rows}) != EVAL_COUNT:
        raise ValueError(f"Expected {EVAL_COUNT} distinct tasks in examples.csv")
    return rows


def verify_sample(sample, expected):
    # Check actual token IDs to catch a changed template or a stale prepared file.
    if sample.keys() != expected.keys() | {"input_ids"}:
        raise ValueError(f"Unexpected fields in sample {expected['task_id']}")
    ids = sample["input_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()
    if (any(sample[key] != value for key, value in expected.items())
            or len(ids) != expected["input_tokens"] or len(ids) > MAX_INPUT_TOKENS
            or digest != expected["input_ids_sha256"]):
        raise ValueError(f"Sample {expected['task_id']} differs from examples.csv")


def load_samples(path):
    with Path(path).open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    manifest = read_manifest()
    if len(samples) != len(manifest):
        raise ValueError(f"Expected {len(manifest)} samples in {path}, got {len(samples)}")
    for sample, expected in zip(samples, manifest):
        verify_sample(sample, expected)
    return samples


def prepare_samples(records, tokenizer):
    by_id = {(row["task_id"], row["trial"]): row for row in records}
    samples = []
    for expected in read_manifest():
        record = by_id[(expected["task_id"], expected["trial"])]
        sample = dict(expected)
        sample["input_ids"] = encode_prompt(record, tokenizer)
        sample["label"] = "success" if record["reward"] == 1 else "failure"
        verify_sample(sample, expected)
        samples.append(sample)
    return samples


def download_model(work_dir):
    from huggingface_hub import snapshot_download

    dest = work_dir / "model" / MODEL_REVISION
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=dest,
                      allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"])
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (dest / shard).is_file():
            raise FileNotFoundError(f"Missing Qwen weight shard: {dest / shard}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR,
                        help="Directory for model/<revision> and data/examples.jsonl")
    parser.add_argument("--output-dir", type=Path, help="Prepare only the dataset in this directory")
    parser.add_argument("--source-json", type=Path, help="Local copy of the pinned retail JSON")
    parser.add_argument("--model-path", type=Path, help="Local snapshot with the pinned tokenizer")
    args = parser.parse_args()
    model_path = args.model_path
    if model_path is None and args.output_dir is None:
        model_path = download_model(args.work_dir)
    output = args.output_dir or args.work_dir / "data"
    output.mkdir(parents=True, exist_ok=True)
    records = load_records(args.source_json, output / "gpt-4o-retail.json")
    samples = prepare_samples(records, load_tokenizer(model_path))
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in samples)
    atomic_write(output / "examples.jsonl", data.encode())
    print(f"Prepared {len(samples)} verified samples in {output / 'examples.jsonl'}")


if __name__ == "__main__":
    main()
