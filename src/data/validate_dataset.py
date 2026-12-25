import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/raw/SciTLDR-A")

for filename in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
    path = DATA_DIR / filename

    records = [
        json.loads(line)
        for line in path.open(encoding="utf-8")
        if line.strip()
    ]

    print(f"\n{'=' * 55}")
    print(filename)
    print(f"Records: {len(records)}")

    target_counts = Counter()
    source_lengths = []
    alignment_errors = 0
    missing_fields = 0

    for record in records:
        required = [
            "source", "source_labels", "rouge_scores",
            "paper_id", "target", "title"
        ]

        if any(key not in record or record[key] is None
               for key in required):
            missing_fields += 1
            continue

        source = record["source"]
        labels = record["source_labels"]
        scores = record["rouge_scores"]
        targets = record["target"]

        if not (len(source) == len(labels) == len(scores)):
            alignment_errors += 1

        target_counts[len(targets)] += 1
        source_lengths.append(len(source))

    print("Missing fields:", missing_fields)
    print("Sentence alignment errors:", alignment_errors)
    print("Reference summary distribution:", dict(target_counts))

    if source_lengths:
        print("Minimum source sentences:", min(source_lengths))
        print("Maximum source sentences:", max(source_lengths))
        print("Average source sentences:",
              round(sum(source_lengths) / len(source_lengths), 2))
