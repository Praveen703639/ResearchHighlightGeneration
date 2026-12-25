import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/raw/SciTLDR-A")
FILES = ["train.jsonl", "dev.jsonl", "test.jsonl"]

for filename in FILES:
    path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print(f"DATASET: {filename}")
    print("=" * 65)

    total = 0
    invalid = 0
    key_counts = Counter()
    examples = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                total += 1
                key_counts.update(record.keys())

                if len(examples) < 2:
                    examples.append(record)

            except json.JSONDecodeError as error:
                invalid += 1
                print(f"Invalid JSON at line {line_number}: {error}")

    print(f"Total records: {total}")
    print(f"Invalid records: {invalid}")
    print(f"Fields found: {dict(key_counts)}")

    for index, record in enumerate(examples, start=1):
        print(f"\n--- Example {index} ---")

        for key, value in record.items():
            if isinstance(value, str):
                preview = value[:300].replace("\n", " ")
                print(f"{key} [string]: {preview}")

            elif isinstance(value, list):
                print(f"{key} [list, length={len(value)}]")

                if value:
                    print(f"  First item: {str(value[0])[:200]}")

            else:
                print(f"{key} [{type(value).__name__}]: {value}")
