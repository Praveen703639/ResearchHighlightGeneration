from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class ResearchHighlightPredictor:
    """Generate research highlights using the fine-tuned FLAN-T5 model."""

    PREFIX = "Generate a concise research highlight: "
    MAX_SOURCE_LENGTH = 512
    MAX_NEW_TOKENS = 96
    NUM_BEAMS = 4

    HF_MODEL_ID = (
        "PraveenBhai/research-highlight-generation-flan-t5-small"
    )

    def __init__(self, model_dir=None):
        project_root = Path(__file__).resolve().parents[2]

        if model_dir is not None:
            self.model_dir = Path(model_dir)

            if not self.model_dir.is_dir():
                raise FileNotFoundError(
                    f"Fine-tuned model directory not found: {self.model_dir}"
                )

            model_source = str(self.model_dir)

        else:
            local_model_dir = (
                project_root / "outputs" / "flan_t5_small" / "final_model"
            )

            if local_model_dir.is_dir():
                self.model_dir = local_model_dir
                model_source = str(local_model_dir)
            else:
                self.model_dir = None
                model_source = self.HF_MODEL_ID

        self.model_source = model_source

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_source
        )

        self.model.to(self.device)
        self.model.eval()

    def generate(self, source_text: str) -> str:
        """Generate one concise research highlight."""

        if not isinstance(source_text, str):
            raise TypeError("Source text must be a string.")

        cleaned_text = " ".join(source_text.split())

        if not cleaned_text:
            raise ValueError("Please provide non-empty research text.")

        model_input = self.PREFIX + cleaned_text

        inputs = self.tokenizer(
            model_input,
            max_length=self.MAX_SOURCE_LENGTH,
            truncation=True,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.MAX_NEW_TOKENS,
                num_beams=self.NUM_BEAMS,
                early_stopping=True,
                do_sample=False,
            )

        prediction = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        return prediction.strip()
