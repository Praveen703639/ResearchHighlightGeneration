import json
from pathlib import Path

DATA_DIR = Path("data/raw/SciTLDR-A")

for filename in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
    path = DATA_DIR / filename
    print(f"\n{'=' * 60}\n{filename}\n{'=' * 60}")

    mismatch_count = 0

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            source = record.get("source", [])
            labels = record.get("source_labels", [])
            scores = record.get("rouge_scores", [])

            if len(source) != len(labels) or len(source) != len(scores):
                mismatch_count += 1

                if mismatch_count <= 5:
                    print(f"\nLine: {line_number}")
                    print(f"Paper ID: {record.get('paper_id')}")
                    print(
                        f"Source: {len(source)}, "
                        f"Labels: {len(labels)}, "
                        f"ROUGE scores: {len(scores)}"
                    )
                    print("Target count:", len(record.get("target", [])))
                    print("First source sentence:",
                          str(source[0])[:200] if source else "EMPTY")

    print(f"\nTotal mismatches: {mismatch_count}")
