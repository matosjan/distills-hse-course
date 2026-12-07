"""Оценка исходной Qwen в FP16 на тех же траекториях, что и у 4-битных моделей."""

from inference import load_model, run_experiment


def load_fp16(directory):
    import torch

    return load_model(directory, torch_dtype=torch.float16)


if __name__ == "__main__":
    run_experiment("fp16", load_fp16)
