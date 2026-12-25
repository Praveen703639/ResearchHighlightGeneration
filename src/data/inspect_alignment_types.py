import json
from pathlib import Path

DATA_DIR = Path("data/raw/SciTLDR-A")

for filename in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
    path = DATA_DIR / filename

    source_label_errors = 0
    source_rouge_errors = 0
    both_errors = 0
    examples = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            source_len = len(record["source"])
            label_len = len(record["source_labels"])
            rouge_len = len(record["rouge_scores"])

            label_error = source_len != label_len
            rouge_error = source_len != rouge_len

            if label_error:
                source_label_errors += 1

            if rouge_error:
                source_rouge_errors += 1

            if label_error and rouge_error:
                both_errors += 1

            if (label_error or rouge_error) and len(examples) < 3:
                examples.append({
                    "line": line_number,
                    "paper_id": record["paper_id"],
                    "source": source_len,
                    "labels": label_len,
                    "rouge": rouge_len
                })

    print("\n" + "=" * 55)
    print(filename)
    print("=" * 55)
    print("Source-label mismatches:", source_label_errors)
    print("Source-ROUGE mismatches:", source_rouge_errors)
    print("Both mismatched:", both_errors)
    print("Examples:", examples)
