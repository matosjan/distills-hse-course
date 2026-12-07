"""Общие настройки инференса Qwen и измерений на одной NVIDIA V100."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from prepare import DEFAULT_WORK_DIR, HERE, MODEL_ID, MODEL_REVISION, atomic_write, load_samples


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def gpu_environment():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Для замеров требуется выделенная V100 32 ГБ с CUDA.")
    props = torch.cuda.get_device_properties(0)
    if "V100" not in props.name or props.total_memory < 30 * 1024**3:
        raise RuntimeError(f"Ожидалась V100 32 ГБ, получена {props.name}, {props.total_memory} байт.")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    return {
        "gpu_name": props.name, "gpu_uuid": str(props.uuid), "gpu_total_bytes": props.total_memory,
        "compute_capability": f"{props.major}.{props.minor}", "python": platform.python_version(),
        "cuda_runtime": torch.version.cuda, "driver": driver,
        "packages": {name: version(name) for name in
                     ("torch", "transformers", "accelerate", "bitsandbytes", "safetensors", "tokenizers")},
    }


def load_model(directory, **precision_options):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if directory.resolve().name != MODEL_REVISION:
        raise ValueError(f"Expected local model snapshot in a directory named {MODEL_REVISION}.")
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    if (config.model_type, config.num_hidden_layers, config.hidden_size) != ("qwen2", 28, 3584):
        raise ValueError("Unexpected Qwen model configuration.")
    if getattr(config, "quantization_config", None):
        raise ValueError("Use the original floating-point snapshot for all three runs.")

    model = AutoModelForCausalLM.from_pretrained(
        directory, config=config, device_map={"": 0}, attn_implementation="sdpa",
        local_files_only=True, use_safetensors=True, **precision_options,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left")
    return model, tokenizer


def inspect_model(model, mode):
    """Проверяем реальные параметры и состояние CUDA-квантизации после загрузки."""
    import bitsandbytes as bnb
    import torch

    device = torch.device("cuda", 0)
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        if tensor.device != device:
            raise RuntimeError(f"{name} resides on {tensor.device}, expected {device}.")
    expected = {f"model.layers.{i}.{proj}" for i in range(28) for proj in PROJECTIONS}
    quantized = {name for name, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)}
    if quantized != (set() if mode == "fp16" else expected):
        raise RuntimeError(f"Unexpected set of quantized layers ({len(quantized)} layers).")
    for name in sorted(expected):
        layer = model.get_submodule(name)
        if mode == "fp16":
            if not isinstance(layer, torch.nn.Linear) or layer.weight.dtype != torch.float16:
                raise RuntimeError(f"Expected an FP16 linear projection at {name}.")
            continue
        state = layer.weight.quant_state
        if not (state is not None and state.quant_type == mode and state.blocksize == 64
                and not state.nested and state.absmax.device == device and state.code.device == device
                and layer.weight.dtype == torch.uint8 and layer.compute_dtype == torch.float16):
            raise RuntimeError(f"Unexpected quantization settings in {name}.")
    if any(p.dtype != torch.float16 for p in model.parameters() if p.is_floating_point()):
        raise RuntimeError("Floating-point parameters must all be FP16.")
    return {
        "id": MODEL_ID, "revision": MODEL_REVISION, "projection_count": len(expected),
        "quantized_projection_count": len(quantized), "block_size": 64 if quantized else None,
        "double_quant": False, "compute_dtype": "float16", "cache_dtype": "float16",
    }


def verify_cache(cache, device):
    import torch

    if len(cache) != 28 or any(
        tensor.dtype != torch.float16 or tensor.device != device
        for key, value in cache for tensor in (key, value)
    ):
        raise RuntimeError("Expected FP16 keys and values on GPU in all decoder layers.")


def serialized_weight_bytes(model):
    # Measure the actual safetensors files, including block scales and file headers.
    with tempfile.TemporaryDirectory(prefix="qwen-weights-") as tmp:
        model.save_pretrained(tmp, safe_serialization=True, max_shard_size="1GB")
        files = list(Path(tmp).glob("*.safetensors"))
        if not files:
            raise RuntimeError("save_pretrained produced no safetensors weights.")
        return sum(path.stat().st_size for path in files)


def generation_settings(model, tokenizer):
    from transformers import GenerationConfig

    # The checkpoint's sampling preset is disabled. Start from an explicit greedy
    # configuration and retain every stop token declared by Qwen.
    return GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )


def make_batches(rows, size, tokenizer):
    # The mask distinguishes left padding from tokens in each actual prompt.
    return [
        tokenizer.pad({"input_ids": [r["input_ids"] for r in rows[i:i + size]]},
                      padding=True, return_attention_mask=True, return_tensors="pt")
        for i in range(0, len(rows), size)
    ]


def generate_batch(model, settings, batch, *, check_cache=False):
    # Keep CPU batches unchanged so warm-up and all three repetitions include
    # the same CPU-to-GPU transfer and release each batch after generation.
    inputs = {name: tensor.to(model.device) for name, tensor in batch.items()}
    outputs = model.generate(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
        generation_config=settings, logits_to_keep=1, return_dict_in_generate=check_cache,
    )
    if check_cache:
        # Inspect the cache produced by the first real trajectory.
        verify_cache(outputs.past_key_values, model.device)
        outputs = outputs.sequences
    return outputs[:, inputs["input_ids"].shape[1]:].cpu().tolist()


def generated_ids(tokens, stop_ids):
    # Count the first generated EOS, excluding all later batch padding. Qwen's
    # generation config can contain multiple stop IDs, one also used as padding.
    for i, token in enumerate(tokens):
        if token in stop_ids:
            return tokens[:i + 1]
    return tokens


def predictions(model, tokenizer, settings, samples, stop_ids):
    records = []
    for i, row in enumerate(samples):
        batch, = make_batches([row], 1, tokenizer)
        tokens, = generate_batch(model, settings, batch, check_cache=(i == 0))
        tokens = generated_ids(tokens, stop_ids)
        records.append({
            "task_id": row["task_id"], "trial": row["trial"], "label": row["label"],
            "input_tokens": row["input_tokens"], "output_tokens": len(tokens),
            "response": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        })
    return records


def timed_pass(model, settings, batches, stop_ids):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    outputs = []
    for batch in batches:
        outputs.extend(generate_batch(model, settings, batch))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return {
        "seconds": seconds, "peak_bytes": torch.cuda.max_memory_allocated(),
        "output_tokens": sum(len(generated_ids(tokens, stop_ids)) for tokens in outputs),
        "trajectories": len(outputs),
    }


def benchmark(model, tokenizer, settings, rows, stop_ids):
    import torch

    rows = sorted((r for r in rows if r["benchmark_group"]),
                  key=lambda r: (r["input_tokens"], r["task_id"]))
    if Counter(r["benchmark_group"] for r in rows) != {"short": 4, "medium": 4, "long": 4}:
        raise ValueError("Expected four benchmark trajectories in each length group.")
    records = []
    for size in (1, 2, 4, 8):
        batches = make_batches(rows, size, tokenizer)
        # Repeat zero warms up every shape, including the final partial batch.
        for repeat in range(4):
            try:
                stats = timed_pass(model, settings, batches, stop_ids)
            except torch.cuda.OutOfMemoryError:
                records.append({"batch_size": size, "repeat": repeat, "status": "oom"})
                break
            if repeat:
                records.append({"batch_size": size, "repeat": repeat, "status": "ok", **stats})
        # After an OOM leave its traceback scope before releasing cached blocks.
        del batches
        gc.collect()
        torch.cuda.empty_cache()
    return records


def run_experiment(mode, load):
    parser = argparse.ArgumentParser(description=f"Qwen {mode.upper()}: качество, скорость и память на V100.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR,
                        help="Каталог с подготовленными данными и весами")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results",
                        help="Каталог с результатами измерений")
    args = parser.parse_args()

    import torch

    path = args.work_dir / "data" / "examples.jsonl"
    samples = load_samples(path)
    sample_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    environment = gpu_environment()
    model, tokenizer = load(args.work_dir / "model" / MODEL_REVISION)
    settings = generation_settings(model, tokenizer)
    eos = settings.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    with torch.inference_mode():
        info = inspect_model(model, mode)
        info["weight_bytes"] = serialized_weight_bytes(model)
        quality = predictions(model, tokenizer, settings, samples, stop_ids)
        bench = benchmark(model, tokenizer, settings, samples, stop_ids)

    result = {"mode": mode, "samples_sha256": sample_hash, "environment": environment,
              "model": info, "quality": quality, "bench": bench}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    output = args.results_dir / f"{mode}.json"
    atomic_write(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    print(output)
