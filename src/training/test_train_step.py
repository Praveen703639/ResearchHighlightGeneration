import math
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from src.training import training_config as config
from src.training.callbacks import TrainingMonitorCallback


def main():
    set_seed(config.SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    output_dir = config.OUTPUT_DIR / "training_smoke_test_fp32"

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Smoke-test directory already contains files: {output_dir}. "
            "Inspect it before deleting or reusing it."
        )

    print("=" * 60)
    print("ONE-STEP TRAINING SMOKE TEST")
    print("=" * 60)
    print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading tokenized training data...")
    dataset = load_from_disk(str(config.TRAIN_DATA_DIR))

    if len(dataset) < 8:
        raise ValueError("At least 8 training examples are required.")

    smoke_dataset = dataset.select(range(8))
    print("Smoke-test examples:", len(smoke_dataset))

    print("\nLoading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_NAME)

    model.config.use_cache = False


    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    # Keep a copy of one parameter to verify an optimizer update.
    parameter_before = model.shared.weight.detach().cpu().clone()

    torch.cuda.reset_peak_memory_stats()

    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),

        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,

        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=0,
        max_grad_norm=config.MAX_GRAD_NORM,

        fp16=False,
        gradient_checkpointing=True,

        eval_strategy="no",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=1,

        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=True,

        optim="adamw_torch",
        seed=config.SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=smoke_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[TrainingMonitorCallback()],
    )

    print("\nRunning exactly one optimizer step...")
    result = trainer.train()

    if trainer.state.global_step != 1:
        raise RuntimeError(
            f"Expected 1 optimizer step, got {trainer.state.global_step}."
        )

    train_loss = result.metrics.get("train_loss")

    if train_loss is None or not math.isfinite(train_loss):
        raise RuntimeError(f"Training loss is invalid: {train_loss}")

    parameter_after = model.shared.weight.detach().cpu()
    parameter_changed = not torch.equal(
        parameter_before,
        parameter_after,
    )

    if not parameter_changed:
        raise RuntimeError("Model weights did not change after training.")

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    print("\n" + "=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)
    print("Optimizer steps:", trainer.state.global_step)
    print("Training loss:", train_loss)
    print("Model weights updated:", parameter_changed)
    print(f"Peak GPU memory allocated: {peak_memory:.2f} GB")
    print("GPU:", torch.cuda.get_device_name(0))
    print("\nONE-STEP TRAINING TEST PASSED.")


if __name__ == "__main__":
    main()
