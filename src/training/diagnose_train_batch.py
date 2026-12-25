import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
)

from src.training import training_config as config


def inspect_gradients(model):
    gradients = [
        p.grad.detach()
        for p in model.parameters()
        if p.grad is not None
    ]

    if not gradients:
        return False, float("nan")

    all_finite = all(torch.isfinite(g).all().item() for g in gradients)

    total_norm = torch.sqrt(
        sum(torch.sum(g.float() ** 2) for g in gradients)
    ).item()

    return all_finite, total_norm


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print("Loading one real training example...")
    dataset = load_from_disk(str(config.TRAIN_DATA_DIR))
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    batch = collator([dataset[0]])

    print("Input shape:", tuple(batch["input_ids"].shape))
    print("Label shape:", tuple(batch["labels"].shape))
    print("Valid labels:", (batch["labels"] != -100).sum().item())

    print("\nLoading model in default precision...")
    model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_NAME)
    model = model.to("cuda")
    model.config.use_cache = False
    model.train()

    batch = {key: value.to("cuda") for key, value in batch.items()}

    print("\n========== FP32 TEST ==========")
    model.zero_grad(set_to_none=True)

    output = model(**batch)

    print("Loss:", output.loss.item())
    print("Loss finite:", torch.isfinite(output.loss).item())
    print("Logits finite:", torch.isfinite(output.logits).all().item())

    output.loss.backward()

    finite, norm = inspect_gradients(model)
    print("Gradients finite:", finite)
    print("Gradient norm:", norm)

    print("\n========== FP16 AUTocast TEST ==========")
    model.zero_grad(set_to_none=True)

    with torch.autocast("cuda", dtype=torch.float16):
        output = model(**batch)

    print("Loss:", output.loss.item())
    print("Loss finite:", torch.isfinite(output.loss).item())
    print("Logits finite:", torch.isfinite(output.logits).all().item())

    output.loss.backward()

    finite, norm = inspect_gradients(model)
    print("Gradients finite:", finite)
    print("Gradient norm:", norm)

    print("\n========== GPU MEMORY ==========")
    print(
        "Peak allocated:",
        f"{torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB",
    )

    print("\nDiagnostic completed. No optimizer step was performed.")


if __name__ == "__main__":
    main()
