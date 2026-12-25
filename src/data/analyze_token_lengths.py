import json
from pathlib import Path
from transformers import AutoTokenizer

DATA_DIR = Path("data/raw/SciTLDR-A")

MODEL_NAME = "google/flan-t5-small"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

for filename in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
    source_lengths = []
    target_lengths = []

    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            source_text = " ".join(record["source"])

            source_tokens = tokenizer(
                source_text,
                truncation=False
            )["input_ids"]

            source_lengths.append(len(source_tokens))

            for target in record["target"]:
                target_tokens = tokenizer(
                    target,
                    truncation=False
                )["input_ids"]

                target_lengths.append(len(target_tokens))

    print("\n" + "=" * 55)
    print(filename)
    print("=" * 55)

    for name, lengths in [
        ("Source", source_lengths),
        ("Target", target_lengths)
    ]:
        lengths.sort()

        def percentile(values, p):
            index = round((len(values) - 1) * p)
            return values[index]

        print(f"\n{name} token lengths")
        print("Count:", len(lengths))
        print("Minimum:", min(lengths))
        print("Median:", percentile(lengths, 0.50))
        print("90th percentile:", percentile(lengths, 0.90))
        print("95th percentile:", percentile(lengths, 0.95))
        print("99th percentile:", percentile(lengths, 0.99))
        print("Maximum:", max(lengths))
