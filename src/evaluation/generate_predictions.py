import json
import time
import torch

from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.training import training_config as config


MODEL_DIR = config.OUTPUT_DIR / "final_model"
TEST_FILE = config.ROOT / "data" / "processed" / "test.jsonl"
TOKENIZED_TEST_DIR = config.ROOT / "data" / "tokenized" / "test"

OUTPUT_FILE = (
    config.OUTPUT_DIR
    / "evaluation"
    / "test_predictions.jsonl"
)

NUM_BEAMS = 4


def main():
    print("=" * 65)
    print("FULL TEST-SET INFERENCE")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_FILE}\n"
            "Refusing to overwrite existing predictions."
        )

    # Load processed test records
    print("\nLoading processed test records...")

    records = []

    with TEST_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    print("Processed records:", len(records))

    # Load tokenized test dataset
    print("\nLoading tokenized test dataset...")

    dataset = load_from_disk(str(TOKENIZED_TEST_DIR))

    print("Tokenized records:", len(dataset))

    if len(records) != len(dataset):
        raise ValueError(
            "Processed and tokenized dataset sizes do not match."
        )

    # Validate required fields
    for index, record in enumerate(records):
        required = {"paper_id", "title", "references"}

        if not required.issubset(record):
            raise ValueError(
                f"Missing metadata fields in test record {index}."
            )

        if not record["references"]:
            raise ValueError(
                f"No references found for test record {index}."
            )

        if not dataset[index]["input_ids"]:
            raise ValueError(
                f"Empty tokenized input at index {index}."
            )

    # Load model and tokenizer
    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    print("Loading fine-tuned model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(MODEL_DIR)
    )

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    model.to(device)
    model.eval()

    # Prepare output directory
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.time()

    print("\nStarting inference...")
    print("Total papers:", len(records))
    print("Beam count:", NUM_BEAMS)

    with OUTPUT_FILE.open(
        "x",
        encoding="utf-8"
    ) as output:

        for index, record in enumerate(records):

            example = dataset[index]

            input_ids = torch.tensor(
                [example["input_ids"]],
                dtype=torch.long,
                device=device
            )

            attention_mask = torch.tensor(
                [example["attention_mask"]],
                dtype=torch.long,
                device=device
            )

            with torch.inference_mode():
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=config.MAX_TARGET_LENGTH,
                    num_beams=NUM_BEAMS,
                    early_stopping=True,
                    do_sample=False
                )

            prediction = tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True
            ).strip()

            if not prediction:
                raise RuntimeError(
                    f"Empty prediction at test index {index}."
                )

            result = {
                "paper_id": record["paper_id"],
                "title": record["title"],
                "prediction": prediction,
                "references": record["references"]
            }

            output.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            # Flush each completed prediction to disk
            output.flush()

            completed = index + 1

            if completed % 50 == 0 or completed == len(records):
                elapsed = time.time() - start_time

                print(
                    f"Progress: {completed}/{len(records)} "
                    f"| Elapsed: {elapsed:.1f}s"
                )

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("INFERENCE COMPLETED")
    print("=" * 65)

    print("Total predictions:", len(records))
    print("Output file:", OUTPUT_FILE)
    print(f"Runtime: {elapsed:.2f} seconds")

    print("\nGPU memory:")
    print(
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )
    print(
        f"Reserved: "
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
    )


if __name__ == "__main__":
    main()
