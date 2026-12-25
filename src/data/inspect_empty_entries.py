import json
from pathlib import Path

DATA_DIR = Path("data/raw/SciTLDR-A")

for filename in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
    path = DATA_DIR / filename

    empty_source_records = 0
    empty_source_sentences = 0
    empty_targets = 0

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            empty_indices = [
                i for i, sentence in enumerate(record["source"])
                if not isinstance(sentence, str) or not sentence.strip()
            ]

            if empty_indices:
                empty_source_records += 1
                empty_source_sentences += len(empty_indices)

                print("\nPaper ID:", record["paper_id"])
                print("Line:", line_number)

                for index in empty_indices:
                    print("Empty source index:", index)
                    print("Source value:", repr(record["source"][index]))
                    print("Corresponding label:",
                          record["source_labels"][index])

            for target in record["target"]:
                if not isinstance(target, str) or not target.strip():
                    empty_targets += 1

    print("\nEmpty-source records:", empty_source_records)
    print("Empty source sentences:", empty_source_sentences)
    print("Empty target summaries:", empty_targets)
