import argparse
import math
import os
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune FLAN-T5-small for research highlight generation."
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Explicit checkpoint path to resume training from.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    set_seed(config.SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Training is configured for GPU execution."
        )

    if not config.TRAIN_DATA_DIR.exists():
        raise FileNotFoundError(config.TRAIN_DATA_DIR)

    if not config.DEV_DATA_DIR.exists():
        raise FileNotFoundError(config.DEV_DATA_DIR)

    final_model_dir = config.OUTPUT_DIR / "final_model"

    if args.resume_from_checkpoint is None:
        if config.CHECKPOINT_DIR.exists() and any(config.CHECKPOINT_DIR.iterdir()):
            raise FileExistsError(
                f"Checkpoint directory is not empty: {config.CHECKPOINT_DIR}. "
                "Specify an existing checkpoint to resume."
            )

        if final_model_dir.exists() and any(final_model_dir.iterdir()):
            raise FileExistsError(
                f"Final model directory already contains files: {final_model_dir}"
            )

    print("=" * 65)
    print("RESEARCH HIGHLIGHT GENERATION - MODEL TRAINING")
    print("=" * 65)
    print("Model:", config.MODEL_NAME)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    print("\nLoading tokenized datasets...")

    train_dataset = load_from_disk(str(config.TRAIN_DATA_DIR))
    eval_dataset = load_from_disk(str(config.DEV_DATA_DIR))

    if len(train_dataset) == 0 or len(eval_dataset) == 0:
        raise ValueError("Training or validation dataset is empty.")

    required_columns = {"input_ids", "attention_mask", "labels"}

    for name, dataset in (
        ("train", train_dataset),
        ("validation", eval_dataset),
    ):
        missing = required_columns - set(dataset.column_names)
        if missing:
            raise ValueError(f"{name} dataset is missing columns: {missing}")

    print("Training records:", len(train_dataset))
    print("Validation records:", len(eval_dataset))

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    print("Loading pretrained model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_NAME)

    # Gradient checkpointing is incompatible with the generation cache.
    model.config.use_cache = False


    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    effective_batch_size = (
        config.PER_DEVICE_TRAIN_BATCH_SIZE
        * config.GRADIENT_ACCUMULATION_STEPS
    )

    steps_per_epoch = math.ceil(
        len(train_dataset)
        / effective_batch_size
    )

    total_steps = steps_per_epoch * config.NUM_TRAIN_EPOCHS
    warmup_steps = math.ceil(total_steps * config.WARMUP_RATIO)

    print("\nTraining plan")
    print("-" * 45)
    print("Epochs:", config.NUM_TRAIN_EPOCHS)
    print("Per-device batch:", config.PER_DEVICE_TRAIN_BATCH_SIZE)
    print("Gradient accumulation:", config.GRADIENT_ACCUMULATION_STEPS)
    print("Effective batch:", effective_batch_size)
    print("Steps per epoch:", steps_per_epoch)
    print("Total optimizer steps:", total_steps)
    print("Warmup steps:", warmup_steps)
    print("Learning rate:", config.LEARNING_RATE)
    print("FP16:", config.FP16)
    print("Activation checkpointing:", config.ACTIVATION_CHECKPOINTING)
    print("-" * 45)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(config.CHECKPOINT_DIR),

        num_train_epochs=config.NUM_TRAIN_EPOCHS,

        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,

        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        max_grad_norm=config.MAX_GRAD_NORM,

        fp16=config.FP16,
        activation_checkpointing=config.ACTIVATION_CHECKPOINTING,

        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=config.LOGGING_STEPS,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=config.SAVE_TOTAL_LIMIT,

        predict_with_generate=False,

        report_to=["tensorboard"],

        dataloader_num_workers=config.NUM_WORKERS,
        dataloader_pin_memory=True,

        optim="adamw_torch",
        seed=config.SEED,

        fp16_full_eval=False,
    )

    os.environ["TENSORBOARD_LOGGING_DIR"] = str(config.LOG_DIR)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[TrainingMonitorCallback()],
    )

    print("\nStarting training...")
    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )

    print("\nSaving final model...")
    model.config.use_cache = True

    final_model_dir = config.OUTPUT_DIR / "final_model"
    final_model_dir.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    trainer.save_state()

    print("\nTraining metrics:")
    for key, value in train_result.metrics.items():
        print(f"{key}: {value}")

    print("\nFinal model saved to:", final_model_dir)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("\nTRAINING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
