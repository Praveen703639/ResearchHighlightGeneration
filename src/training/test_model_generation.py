import torch

from pathlib import Path
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSeq2SeqLM,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "google/flan-t5-small"
TRAIN_DATA = ROOT / "data" / "tokenized" / "train"


def main():
    print("=" * 55)
    print("CORRECTED FLAN-T5 MODEL TEST")
    print("=" * 55)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    config = AutoConfig.from_pretrained(MODEL_NAME)

    print("Model:", MODEL_NAME)
    print("Tie word embeddings:", config.tie_word_embeddings)

    print("\nLoading model with original configuration...")

    model, loading_info = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        output_loading_info=True,
    )

    print("\nCheckpoint loading report:")
    print("Missing keys:", loading_info.get("missing_keys", []))
    print("Unexpected keys:", loading_info.get("unexpected_keys", []))
    print("Mismatched keys:", loading_info.get("mismatched_keys", []))

    if loading_info.get("missing_keys"):
        raise RuntimeError(
            "Checkpoint has missing parameters. "
            "Do not continue to generation or training."
        )

    model = model.to(device)
    model.eval()

    print("\nEmbedding inspection:")
    print("Shared:", tuple(model.shared.weight.shape))
    print("Encoder:", tuple(model.encoder.embed_tokens.weight.shape))
    print("Decoder:", tuple(model.decoder.embed_tokens.weight.shape))
    print("LM head:", tuple(model.lm_head.weight.shape))

    print(
        "Encoder uses shared storage:",
        model.encoder.embed_tokens.weight.data_ptr()
        == model.shared.weight.data_ptr(),
    )

    print(
        "Decoder uses shared storage:",
        model.decoder.embed_tokens.weight.data_ptr()
        == model.shared.weight.data_ptr(),
    )

    dataset = load_from_disk(str(TRAIN_DATA))
    example = dataset[0]

    input_ids = torch.tensor(
        [example["input_ids"]],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.tensor(
        [example["attention_mask"]],
        dtype=torch.long,
        device=device,
    )

    print("\nInput token count:", input_ids.shape[1])

    print("\nRunning generation...")

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=96,
            num_beams=2,
        )

    prediction = tokenizer.decode(
        generated[0],
        skip_special_tokens=True,
    )

    print("\nGenerated token IDs:", generated[0].tolist())
    print("Generated highlight:", repr(prediction))

    if not prediction.strip():
        raise RuntimeError(
            "Pretrained model generated an empty highlight. "
            "Investigate checkpoint compatibility before training."
        )

    print("\n" + "=" * 55)
    print("CORRECTED MODEL TEST PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
