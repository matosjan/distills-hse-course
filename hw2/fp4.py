"""Оценка Qwen с 4-битной блочной квантизацией весов в Float4."""

from inference import load_model, run_experiment


def load_fp4(directory):
    import torch
    from transformers import BitsAndBytesConfig

    # Те же 64 веса на блок, точность вычислений и слои, что в опыте NF4.
    # FP4 задаёт другой набор значений для округления весов внутри блока.
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4",
        bnb_4bit_quant_storage=torch.uint8,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
        llm_int8_skip_modules=["lm_head"],
    )
    return load_model(directory, torch_dtype=torch.float16, quantization_config=quantization)


if __name__ == "__main__":
    run_experiment("fp4", load_fp4)
