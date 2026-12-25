import torch
from pathlib import Path
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "google/flan-t5-small"

TRAIN_DATA = ROOT / "data" / "tokenized" / "train"

def main():
    print("=" * 55)
    print("FLAN-T5 TRAINING READINESS TEST")
    print("=" * 55)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. GPU test cannot continue.")

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
    )

    model.to(device)
    model.eval()

    print("Model parameters:", sum(p.numel() for p in model.parameters()))

    print("\nLoading tokenized training dataset...")
    dataset = load_from_disk(str(TRAIN_DATA))

    if len(dataset) != 1992:
        raise ValueError("Unexpected training dataset size")

    sample = dataset.select([0])

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt",
    )

    batch = collator([sample[0]])

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    print("Input shape:", tuple(batch["input_ids"].shape))
    print("Attention mask shape:", tuple(batch["attention_mask"].shape))
    print("Label shape:", tuple(batch["labels"].shape))

    print("\nRunning forward pass...")

    with torch.inference_mode():
        outputs = model(**batch)

    loss = outputs.loss

    if loss is None or not torch.isfinite(loss).item():
        raise RuntimeError("Model produced an invalid loss")

    if outputs.logits.ndim != 3:
        raise RuntimeError("Unexpected model logits dimensions")

    print("Training loss:", loss.item())
    print("Logits shape:", tuple(outputs.logits.shape))

    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
    reserved_memory = torch.cuda.max_memory_reserved() / (1024 ** 3)

    print(f"\nPeak GPU allocated memory: {peak_memory:.2f} GB")
    print(f"Peak GPU reserved memory: {reserved_memory:.2f} GB")

    print("\n" + "=" * 55)
    print("MODEL FORWARD-PASS TEST PASSED")
    print("=" * 55)

    del outputs, batch, model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
