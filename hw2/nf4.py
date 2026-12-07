"""Оценка Qwen с 4-битной блочной квантизацией весов в NormalFloat."""

from inference import load_model, run_experiment


def load_nf4(directory):
    import torch
    from transformers import BitsAndBytesConfig

    # При загрузке веса проекций attention и FFN заменяются кодами NF4.
    # Сохраняем масштабы блоков без дополнительной квантизации.
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_quant_storage=torch.uint8,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
        llm_int8_skip_modules=["lm_head"],
    )
    return load_model(directory, torch_dtype=torch.float16, quantization_config=quantization)


if __name__ == "__main__":
    run_experiment("nf4", load_nf4)
