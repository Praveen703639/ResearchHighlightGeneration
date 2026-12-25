import json
import time
import torch

from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "google/flan-t5-small"

TEST_FILE = ROOT / "data" / "processed" / "test.jsonl"
TOKENIZED_TEST_DIR = ROOT / "data" / "tokenized" / "test"

OUTPUT_FILE = (
    ROOT / "outputs" / "flan_t5_small"
    / "evaluation" / "baseline_predictions.jsonl"
)

MAX_NEW_TOKENS = 96
NUM_BEAMS = 4


def main():

    print("=" * 65)
    print("PRETRAINED FLAN-T5-SMALL BASELINE INFERENCE")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_FILE}\n"
            "Refusing to overwrite existing predictions."
        )

    # Load test metadata
    print("\nLoading processed test records...")

    records = []

    with TEST_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    print("Processed records:", len(records))

    # Load tokenized inputs
    print("\nLoading tokenized test dataset...")

    dataset = load_from_disk(str(TOKENIZED_TEST_DIR))

    print("Tokenized records:", len(dataset))

    if len(records) != 618 or len(dataset) != 618:
        raise ValueError("Unexpected test dataset size.")

    # Load original pretrained model
    print("\nLoading pretrained tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading original pretrained model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    model.to(device)
    model.eval()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.time()

    print("\nStarting baseline inference...")
    print("Total papers:", len(records))
    print("Beam count:", NUM_BEAMS)
    print("Maximum new tokens:", MAX_NEW_TOKENS)

    with OUTPUT_FILE.open("x", encoding="utf-8") as output:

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
                    max_new_tokens=MAX_NEW_TOKENS,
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
                    f"Empty prediction at index {index}."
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
    print("BASELINE INFERENCE COMPLETED")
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
