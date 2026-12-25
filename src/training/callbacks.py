import torch
from transformers import TrainerCallback


class TrainingMonitorCallback(TrainerCallback):

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control

        print("\n" + "-" * 55)
        print(f"Training step: {state.global_step}")

        for key in ("loss", "eval_loss", "learning_rate", "epoch"):
            if key in logs:
                print(f"{key}: {logs[key]}")

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            print(f"GPU allocated: {allocated:.2f} GB")
            print(f"GPU reserved: {reserved:.2f} GB")

        print("-" * 55)
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        print("\nTraining started.")
        print("Total planned steps:", state.max_steps)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        print("\nTraining finished.")
        print("Completed steps:", state.global_step)
        return control
