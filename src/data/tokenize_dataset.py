import json
from pathlib import Path

from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "tokenized"

MODEL_NAME = "google/flan-t5-small"

MAX_SOURCE_LENGTH = 512
MAX_TARGET_LENGTH = 96

SPLITS = ("train", "dev", "test")


def load_records(split):
    path = PROCESSED_DIR / f"{split}.jsonl"

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            record = json.loads(line)

            if not record.get("input_text", "").strip():
                raise ValueError(
                    f"{split}, line {line_number}: Empty input"
                )

            if not record.get("target_text", "").strip():
                raise ValueError(
                    f"{split}, line {line_number}: Empty target"
                )

            records.append(record)

    return records


def tokenize_split(split, tokenizer):
    print("\n" + "=" * 55)
    print(f"TOKENIZING: {split.upper()}")
    print("=" * 55)

    records = load_records(split)

    source_truncations = 0
    target_truncations = 0

    for record in records:
        source_length = len(
            tokenizer(record["input_text"])["input_ids"]
        )

        target_length = len(
            tokenizer(text_target=record["target_text"])["input_ids"]
        )

        actual_source_truncation = source_length > MAX_SOURCE_LENGTH
        actual_target_truncation = target_length > MAX_TARGET_LENGTH

        if actual_source_truncation != record["source_truncated_at_512"]:
            raise ValueError(
                f"{split}, {record['paper_id']}: "
                "Source truncation metadata mismatch"
            )

        source_truncations += actual_source_truncation
        target_truncations += actual_target_truncation

    dataset = Dataset.from_list([
        {
            "input_text": record["input_text"],
            "target_text": record["target_text"],
        }
        for record in records
    ])

    def tokenize_batch(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
        )

        target_outputs = tokenizer(
            text_target=batch["target_text"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
        )

        model_inputs["labels"] = target_outputs["input_ids"]

        return model_inputs

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {split}",
    )

    if len(tokenized_dataset) != len(records):
        raise ValueError(f"{split}: Record count changed")

    for index, item in enumerate(tokenized_dataset):
        if not item["input_ids"]:
            raise ValueError(f"{split}: Empty input IDs at {index}")

        if not item["labels"]:
            raise ValueError(f"{split}: Empty labels at {index}")

        if len(item["input_ids"]) > MAX_SOURCE_LENGTH:
            raise ValueError(f"{split}: Input exceeds maximum length")

        if len(item["labels"]) > MAX_TARGET_LENGTH:
            raise ValueError(f"{split}: Target exceeds maximum length")

    output_path = OUTPUT_DIR / split
    tokenized_dataset.save_to_disk(str(output_path))

    # Independently reload the saved dataset.
    reloaded = load_from_disk(str(output_path))

    if len(reloaded) != len(records):
        raise ValueError(f"{split}: Saved dataset count mismatch")

    if set(reloaded.column_names) != {
        "input_ids",
        "attention_mask",
        "labels",
    }:
        raise ValueError(f"{split}: Unexpected tokenized columns")

    print(f"Records: {len(reloaded)}")
    print(f"Source truncations: {source_truncations}")
    print(f"Target truncations: {target_truncations}")
    print(
        "Maximum encoded input length:",
        max(len(item) for item in reloaded["input_ids"]),
    )
    print(
        "Maximum encoded target length:",
        max(len(item) for item in reloaded["labels"]),
    )
    print(f"Saved and reloaded: {output_path}")
    print(f"{split.upper()}: PASSED")


def main():
    print("=" * 55)
    print("FLAN-T5 TOKENIZATION PIPELINE")
    print("=" * 55)

    for split in SPLITS:
        output_path = OUTPUT_DIR / split

        if output_path.exists():
            raise FileExistsError(
                f"{output_path} already exists. "
                "Inspect it before rerunning; this script will not "
                "overwrite existing tokenized data."
            )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Allow full-length measurements without automatic warnings.
    tokenizer.model_max_length = 1_000_000_000

    print(f"Model tokenizer: {MODEL_NAME}")
    print(f"Maximum source length: {MAX_SOURCE_LENGTH}")
    print(f"Maximum target length: {MAX_TARGET_LENGTH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        tokenize_split(split, tokenizer)

    print("\n" + "=" * 55)
    print("ALL TOKENIZATION CHECKS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
