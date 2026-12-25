import json
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "SciTLDR-A"
OUT_DIR = ROOT / "data" / "processed"

MODEL = "google/flan-t5-small"
MAX_SOURCE = 512
MAX_TARGET = 96
PREFIX = "Generate a concise research highlight: "

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.model_max_length = 1_000_000_000

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "dev", "test"]:
        seen_ids = set()
        stats = Counter()
        distribution = Counter()

        source_path = RAW_DIR / f"{split}.jsonl"
        output_path = OUT_DIR / f"{split}.jsonl"
        temp_path = OUT_DIR / f"{split}.jsonl.tmp"

        try:
            with source_path.open(encoding="utf-8") as src, \
                 temp_path.open("w", encoding="utf-8") as dst:

                for line_no, line in enumerate(src, 1):
                    if not line.strip():
                        continue

                    record = json.loads(line)

                    required = [
                        "source", "source_labels", "rouge_scores",
                        "paper_id", "target", "title"
                    ]

                    for field in required:
                        if field not in record or record[field] is None:
                            raise ValueError(
                                f"{split}:{line_no}: missing {field}"
                            )

                    paper_id = record["paper_id"]
                    if not isinstance(paper_id, str) or not paper_id.strip():
                        raise ValueError(f"{split}:{line_no}: invalid paper_id")

                    if paper_id in seen_ids:
                        raise ValueError(
                            f"{split}:{line_no}: duplicate ID {paper_id}"
                        )
                    seen_ids.add(paper_id)

                    source = record["source"]
                    labels = record["source_labels"]
                    targets = record["target"]

                    if not isinstance(source, list) or not source:
                        raise ValueError(f"{split}:{line_no}: invalid source")

                    if not isinstance(labels, list) or len(source) != len(labels):
                        raise ValueError(
                            f"{split}:{line_no}: source-label mismatch"
                        )

                    if not isinstance(targets, list) or not targets:
                        raise ValueError(f"{split}:{line_no}: invalid targets")

                    if not all(
                        isinstance(t, str) and t.strip() for t in targets
                    ):
                        raise ValueError(f"{split}:{line_no}: empty target")

                    # Remove whitespace-only sentences and their aligned labels.
                    cleaned = [
                        (sentence.strip(), label)
                        for sentence, label in zip(source, labels)
                        if isinstance(sentence, str) and sentence.strip()
                    ]

                    if len(cleaned) != len(source):
                        removed = len(source) - len(cleaned)
                        stats["empty_sentences_removed"] += removed
                        stats["records_cleaned"] += 1

                    if not cleaned:
                        raise ValueError(
                            f"{split}:{line_no}: no usable source sentences"
                        )

                    cleaned_source = [item[0] for item in cleaned]
                    cleaned_labels = [item[1] for item in cleaned]

                    input_text = PREFIX + " ".join(cleaned_source)

                    source_ids = tokenizer(
                        input_text,
                        add_special_tokens=True,
                        truncation=False
                    )["input_ids"]

                    source_length = len(source_ids)
                    source_truncated = source_length > MAX_SOURCE

                    if source_truncated:
                        stats["source_truncations"] += 1

                    for target in targets:
                        target_ids = tokenizer(
                            target,
                            add_special_tokens=True,
                            truncation=False
                        )["input_ids"]

                        if len(target_ids) > MAX_TARGET:
                            stats["target_truncations"] += 1

                    if split == "train" and len(targets) != 1:
                        raise ValueError(
                            f"{split}:{line_no}: expected one reference"
                        )

                    result = {
                        "paper_id": paper_id,
                        "title": record["title"],
                        "input_text": input_text,
                        "target_text": targets[0],
                        "references": targets,
                        "source_labels": cleaned_labels,
                        "source_sentence_count": len(cleaned_source),
                        "removed_empty_sentences": len(source) - len(cleaned),
                        "source_token_count": source_length,
                        "source_truncated_at_512": source_truncated
                    }

                    dst.write(json.dumps(result, ensure_ascii=False) + "\n")

                    stats["records"] += 1
                    stats["references"] += len(targets)
                    distribution[len(targets)] += 1

            temp_path.replace(output_path)

        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        print("\n" + "=" * 55)
        print("SPLIT:", split)
        print("=" * 55)
        print("Records:", stats["records"])
        print("References:", stats["references"])
        print("Reference distribution:", dict(distribution))
        print("Cleaned records:", stats["records_cleaned"])
        print("Empty sentences removed:", stats["empty_sentences_removed"])
        print("Source truncations:", stats["source_truncations"])
        print("Target truncations:", stats["target_truncations"])
        print("Output:", output_path)

    print("\nAll splits processed successfully.")

if __name__ == "__main__":
    main()
