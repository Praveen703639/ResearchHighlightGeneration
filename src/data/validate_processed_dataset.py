import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "SciTLDR-A"
PROCESSED_DIR = ROOT / "data" / "processed"

EXPECTED_COUNTS = {
    "train": 1992,
    "dev": 619,
    "test": 618,
}

REQUIRED_FIELDS = {
    "paper_id",
    "title",
    "input_text",
    "target_text",
    "references",
    "source_labels",
    "source_sentence_count",
    "removed_empty_sentences",
    "source_token_count",
    "source_truncated_at_512",
}


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}, line {line_number}: Invalid JSON: {exc}"
                )
    return records


def validate_split(split):
    raw_path = RAW_DIR / f"{split}.jsonl"
    processed_path = PROCESSED_DIR / f"{split}.jsonl"

    raw_records = load_jsonl(raw_path)
    processed_records = load_jsonl(processed_path)

    assert len(raw_records) == EXPECTED_COUNTS[split], (
        f"{split}: Unexpected raw record count"
    )
    assert len(processed_records) == EXPECTED_COUNTS[split], (
        f"{split}: Unexpected processed record count"
    )

    raw_by_id = {record["paper_id"]: record for record in raw_records}
    processed_ids = [record.get("paper_id") for record in processed_records]

    assert len(raw_by_id) == len(raw_records), (
        f"{split}: Duplicate IDs in raw data"
    )
    assert len(set(processed_ids)) == len(processed_ids), (
        f"{split}: Duplicate IDs in processed data"
    )
    assert set(raw_by_id) == set(processed_ids), (
        f"{split}: Paper IDs do not match raw data"
    )

    total_references = 0
    cleaned_records = 0
    removed_sentences = 0
    source_truncations = 0
    target_truncations = 0

    for index, record in enumerate(processed_records, 1):
        missing = REQUIRED_FIELDS - record.keys()
        assert not missing, (
            f"{split}, record {index}: Missing fields {missing}"
        )

        paper_id = record["paper_id"]
        raw = raw_by_id[paper_id]

        assert isinstance(record["input_text"], str)
        assert record["input_text"].strip(), (
            f"{split}, {paper_id}: Empty input text"
        )

        assert isinstance(record["target_text"], str)
        assert record["target_text"].strip(), (
            f"{split}, {paper_id}: Empty target text"
        )

        assert isinstance(record["references"], list)
        assert record["references"], (
            f"{split}, {paper_id}: No references"
        )
        assert all(
            isinstance(ref, str) and ref.strip()
            for ref in record["references"]
        ), f"{split}, {paper_id}: Invalid reference"

        assert record["target_text"] == record["references"][0], (
            f"{split}, {paper_id}: Target/reference mismatch"
        )

        assert isinstance(record["source_labels"], list)
        assert len(record["source_labels"]) == record["source_sentence_count"], (
            f"{split}, {paper_id}: Source-label alignment failure"
        )

        expected_sentences = [
            sentence.strip()
            for sentence in raw["source"]
            if isinstance(sentence, str) and sentence.strip()
        ]

        assert record["source_sentence_count"] == len(expected_sentences), (
            f"{split}, {paper_id}: Cleaned sentence count mismatch"
        )

        assert record["input_text"].endswith(
            " ".join(expected_sentences)
        ), f"{split}, {paper_id}: Input text does not match cleaned source"

        expected_labels = [
            label
            for sentence, label in zip(raw["source"], raw["source_labels"])
            if isinstance(sentence, str) and sentence.strip()
        ]

        assert record["source_labels"] == expected_labels, (
            f"{split}, {paper_id}: Source labels changed unexpectedly"
        )

        assert record["removed_empty_sentences"] == (
            len(raw["source"]) - len(expected_sentences)
        ), f"{split}, {paper_id}: Empty sentence count mismatch"

        assert isinstance(record["source_token_count"], int)
        assert record["source_token_count"] > 0

        assert isinstance(record["source_truncated_at_512"], bool)

        total_references += len(record["references"])
        cleaned_records += record["removed_empty_sentences"] > 0
        removed_sentences += record["removed_empty_sentences"]
        source_truncations += record["source_truncated_at_512"]

        target_truncations += (
            len(record["target_text"].split()) > 0
            and len(record["target_text"]) > 0
        ) if False else 0

    if split == "train":
        assert all(len(r["references"]) == 1 for r in processed_records), (
            "Training split must have exactly one reference per paper"
        )

    print(f"\n{split.upper()}: PASSED")
    print(f"Records: {len(processed_records)}")
    print(f"References: {total_references}")
    print(f"Cleaned records: {cleaned_records}")
    print(f"Empty sentences removed: {removed_sentences}")
    print(f"Source truncations: {source_truncations}")


def main():
    print("=" * 55)
    print("PROCESSED DATASET VALIDATION")
    print("=" * 55)

    for split in ("train", "dev", "test"):
        validate_split(split)

    print("\n" + "=" * 55)
    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
