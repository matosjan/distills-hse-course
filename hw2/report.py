"""Сравнить измерения из fp16.json, nf4.json и fp4.json."""

import argparse
import csv
import hashlib
import io
import json
import statistics
import textwrap
from pathlib import Path

from prepare import DATA_REVISION, DEFAULT_WORK_DIR, HERE, MAX_INPUT_TOKENS, atomic_write, load_samples


MODES = ("fp16", "nf4", "fp4")
BATCHES = (1, 2, 4, 8)
LABELS = ("success", "failure")
GIB = 1024**3


def parse_verdict(response):
    """Метка в первой строке и непустое объяснение со второй строки."""
    lines = response.splitlines()
    if len(lines) == 2 and lines[0] in LABELS and lines[1].strip():
        return lines[0]
    return "invalid"


def write_csv(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buffer.getvalue().encode("utf-8"))


def read_runs(results, examples):
    samples = load_samples(examples)
    digest = hashlib.sha256(examples.read_bytes()).hexdigest()
    runs = {}
    for mode in MODES:
        path = results / f"{mode}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        if (run["mode"], run["samples_sha256"]) != (mode, digest):
            raise ValueError(f"В {path} другой режим или набор примеров")
        runs[mode] = run

    fp16 = runs["fp16"]
    for mode in ("nf4", "fp4"):
        run = runs[mode]
        for key in ("id", "revision", "projection_count", "compute_dtype", "cache_dtype"):
            if run["model"][key] != fp16["model"][key]:
                raise ValueError(f"Разные настройки модели: {key}")
    for key in ("quantized_projection_count", "block_size", "double_quant"):
        if runs["fp4"]["model"][key] != runs["nf4"]["model"][key]:
            raise ValueError(f"Разные настройки квантизации: {key}")
    return samples, runs


def pair_predictions(samples, runs):
    paired = {}
    for sample in samples:
        key = sample["task_id"], sample["trial"]
        paired[key] = {field: sample[field] for field in ("task_id", "trial", "input_tokens", "label")}
    for mode in MODES:
        seen = set()
        for record in runs[mode]["quality"]:
            key = record["task_id"], record["trial"]
            if key in seen or key not in paired:
                raise ValueError(f"{mode}: повторный или посторонний пример {key}")
            row = paired[key]
            if (record["label"], record["input_tokens"]) != (row["label"], row["input_tokens"]):
                raise ValueError(f"{mode}: не совпали метка или длина для {key}")
            response = record["response"]
            row[mode] = parse_verdict(response)
            row[f"{mode}_response"] = response
            seen.add(key)
        if seen != set(paired):
            raise ValueError(f"{mode}: есть предсказания только для {len(seen)} из {len(paired)} примеров")
    return list(paired.values())


def summarize_bench(runs):
    rows = []
    for mode in MODES:
        records = runs[mode]["bench"]
        if {r["batch_size"] for r in records} != set(BATCHES):
            raise ValueError(f"{mode}: недостающие или неожиданные размеры батча")
        for batch in BATCHES:
            trials = sorted((r for r in records if r["batch_size"] == batch), key=lambda r: r["repeat"])
            ok = [r for r in trials if r["status"] == "ok"]
            oom = [r for r in trials if r["status"] == "oom"]
            if len(ok) + len(oom) != len(trials) or len(oom) > 1:
                raise ValueError(f"{mode}, батч {batch}: неизвестный или повторный статус")
            if [r["repeat"] for r in ok] != list(range(1, len(ok) + 1)):
                raise ValueError(f"{mode}, батч {batch}: пропущен или повторяется замер")
            if any(r["trajectories"] != 12 or r["seconds"] <= 0 or r["peak_bytes"] <= 0
                   or r["output_tokens"] <= 0 for r in ok):
                raise ValueError(f"{mode}, батч {batch}: неполный пакет или некорректный замер")
            summary = dict(mode=mode, batch_size=batch, status="oom" if oom else "ok",
                           repeats_ok=len(ok), seconds=None, min_s=None, max_s=None,
                           trajectories_s=None, output_tokens_s=None, peak_gib=None)
            if oom:
                # Частично прошедший батч остаётся в исходном JSON и не участвует в выборе лучшего.
                if len(ok) >= 3 or oom[0]["repeat"] not in ([0, 1] if not ok else [len(ok) + 1]):
                    raise ValueError(f"{mode}, батч {batch}: некорректный номер повтора с OOM")
            else:
                if len(ok) != 3:
                    raise ValueError(f"{mode}, батч {batch}: нужны три измеренных повтора")
                seconds = [r["seconds"] for r in ok]
                summary.update(seconds=statistics.median(seconds), min_s=min(seconds), max_s=max(seconds),
                               trajectories_s=statistics.median(12 / t for t in seconds),
                               output_tokens_s=statistics.median(r["output_tokens"] / r["seconds"] for r in ok),
                               peak_gib=max(r["peak_bytes"] for r in ok) / GIB)
            rows.append(summary)
    return rows


def percent(part, total):
    return f"{100 * part / total:.1f}%" if total else "—"


def summary_table(runs, paired, timings):
    successful = {(r["mode"], r["batch_size"]): r for r in timings if r["status"] == "ok"}
    common = next((b for b in BATCHES if all((mode, b) in successful for mode in MODES)), None)
    fixed_heading = f"Время при общем батче {common}, с" if common else "Время при общем батче, с"
    lines = [
        f"| Режим | Верно | Валидный формат | Веса, ГиБ | {fixed_heading} | Лучший батч | "
        "Время пакета, с | Траекторий/с | Вых. токенов/с | Пик, ГиБ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    total = len(paired)
    for mode in MODES:
        correct = sum(row[mode] == row["label"] for row in paired)
        valid = sum(row[mode] != "invalid" for row in paired)
        weights = runs[mode]["model"]["weight_bytes"]
        if weights <= 0:
            raise ValueError(f"{mode}: отсутствует измеренный размер весов")

        fixed_time = f"{successful[mode, common]['seconds']:.3f}" if common else "—"
        cells = [
            mode.upper(), f"{correct}/{total} ({percent(correct, total)})",
            f"{valid}/{total} ({percent(valid, total)})", f"{weights / GIB:.2f}", fixed_time,
        ]
        available = [successful[mode, b] for b in BATCHES if (mode, b) in successful]
        if available:
            best = min(available, key=lambda row: row["seconds"])
            cells.extend([
                str(best["batch_size"]), f"{best['seconds']:.3f}", f"{best['trajectories_s']:.2f}",
                f"{best['output_tokens_s']:.2f}", f"{best['peak_gib']:.2f}",
            ])
        else:
            cells.extend(["—"] * 5)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def class_errors(paired):
    lines = []
    for mode in MODES:
        counts = []
        for label in LABELS:
            cases = [row for row in paired if row["label"] == label]
            wrong = sum(row[mode] != label for row in cases)
            invalid = sum(row[mode] == "invalid" for row in cases)
            counts.append(f"для `{label}` {wrong}/{len(cases)} ошибок (из них {invalid} с нарушением формата)")
        lines.append(f"- **{mode.upper()}** — " + ", ".join(counts) + ".")
    return "\n".join(lines)


def disagreements_section(paired):
    differences = [row for row in paired if row["nf4"] != row["fp4"]]
    nf4_correct = sum(row["nf4"] == row["label"] for row in differences)
    fp4_correct = sum(row["fp4"] == row["label"] for row in differences)
    lines = [f"NF4 и FP4 разошлись на {len(differences)} из {len(paired)} задач."]
    if differences:
        lines.append(f"Среди расхождений NF4 дал верный ответ в {nf4_correct}, FP4 — в {fp4_correct}, "
                     f"оба ошиблись в {len(differences) - nf4_correct - fp4_correct}.")
    for row in differences[:3]:
        lines.extend(["", f"- Задача {row['task_id']}, попытка {row['trial']}. Эталон `{row['label']}`, "
                      f"NF4 — `{row['nf4']}`, FP4 — `{row['fp4']}`.", ""])
        for mode in ("nf4", "fp4"):
            excerpt = textwrap.shorten(row[f"{mode}_response"], width=300, placeholder="…")
            lines.append(f"      {mode.upper()}: {excerpt or '(пустой ответ)'}")
    return "\n".join(lines)


def describe_environments(runs):
    gpu_numbers = {}
    lines = []
    for mode in MODES:
        env = runs[mode].get("environment", {})
        gpu = env.get("gpu_name", "GPU не указана")
        if uuid := env.get("gpu_uuid"):
            number = gpu_numbers.setdefault(uuid, len(gpu_numbers) + 1)
            gpu = f"{gpu} (карта {number})"
        line = (
            f"- **{mode.upper()}** — {gpu}. CUDA {env.get('cuda_runtime', '—')}, "
            f"драйвер {env.get('driver', '—')}, Python {env.get('python', '—')}."
        )
        packages = ", ".join(f"{p} {v}" for p, v in sorted(env.get("packages", {}).items()))
        if packages:
            line += f" {packages}."
        lines.append(line)
    return "\n".join(lines)


def generate_report(results, examples, output):
    results, examples, output = map(Path, (results, examples, output))
    samples, runs = read_runs(results, examples)
    paired = pair_predictions(samples, runs)
    timings = summarize_bench(runs)
    model = runs["fp16"]["model"]
    quant = runs["nf4"]["model"]
    double_quant = "включена" if quant["double_quant"] else "отключена"

    report = f"""# Квантизация Qwen2.5-7B-Instruct для оценки траекторий

Сравнили FP16, NF4 и FP4 на {len(paired)} задачах τ-bench Retail.
В NF4 и FP4 квантизованы {quant['quantized_projection_count']} проекций attention и FFN.
Размер блока — {quant['block_size']} веса, двойная квантизация {double_quant}.
Вычисления и KV-cache используют {model['compute_dtype']} и {model['cache_dtype']} соответственно.
Лимит входа — {MAX_INPUT_TOKENS} токенов, жадная генерация — до 256 новых токенов.
[Исходная Qwen][qwen] · [Траектории][data] · [4-битные слои bitsandbytes][bnb]

## Окружение запусков

{describe_environments(runs)}

## Сводка

Время пакета из 12 траекторий — медиана трёх повторов после прогрева.
Для каждого формата показаны время при общем батче и показатели при самом быстром из проверенных батчей.
Пик выделенной памяти — максимум по трём повторам. Размер весов измерен по файлам safetensors.

{summary_table(runs, paired, timings)}

Разброс времени и случаи нехватки памяти приведены для каждого батча. [Все конфигурации](benchmark.csv)

## Ошибки по классам

Невалидный ответ засчитан как ошибка для его истинного класса.

{class_errors(paired)}

## Расхождения NF4 и FP4

{disagreements_section(paired)}

Полные ответы всех трёх моделей приведены рядом с эталоном. [Ответы по траекториям](paired-verdicts.csv)

[qwen]: https://huggingface.co/{model['id']}/tree/{model['revision']}
[data]: https://github.com/sierra-research/tau-bench/blob/{DATA_REVISION}/historical_trajectories/gpt-4o-retail.json
[bnb]: https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit
"""

    # Сначала проверяем полноту всех входов. При ошибке исходные отчёты остаются читаемыми.
    output.parent.mkdir(exist_ok=True, parents=True)
    write_csv(output.parent / "paired-verdicts.csv", paired)
    write_csv(output.parent / "benchmark.csv", timings)
    atomic_write(output, report.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--examples", type=Path, default=DEFAULT_WORK_DIR / "data" / "examples.jsonl")
    parser.add_argument("--output", type=Path, help="По умолчанию report.md в каталоге результатов")
    args = parser.parse_args()
    try:
        generate_report(args.results, args.examples, args.output or args.results / "report.md")
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(1, f"Невозможно собрать отчёт: {error}\n")
