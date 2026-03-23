#!/usr/bin/env python3
"""
Step 2: Train a reward model on the preference dataset.

Uses TRL's RewardTrainer with a small sequence-classification backbone
(distilgpt2 by default) to learn which responses are constructive vs
sycophantic.

Usage:
    python src/train_reward_model.py                          # defaults
    python src/train_reward_model.py --model_name gpt2        # bigger backbone
    python src/train_reward_model.py --epochs 3 --lr 1e-5     # tune training
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
)

# Handle TRL version differences for RewardTrainer
try:
    from trl import RewardTrainer, RewardConfig
    _HAS_REWARD_CONFIG = True
except ImportError:
    from trl import RewardTrainer
    _HAS_REWARD_CONFIG = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import set_seed, load_jsonl, save_json, data_dir, outputs_dir, get_device


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_preference_dataset(split: str, tokenizer, max_length: int) -> Dataset:
    """Load a preference JSONL split and return a HF Dataset.

    TRL RewardTrainer expects columns: input_ids_chosen, attention_mask_chosen,
    input_ids_rejected, attention_mask_rejected.  We tokenize here.
    """
    path = data_dir() / f"preferences_{split}.jsonl"
    records = load_jsonl(path)

    chosen_texts = [r["chosen"] for r in records]
    rejected_texts = [r["rejected"] for r in records]

    chosen_enc = tokenizer(
        chosen_texts, truncation=True, padding="max_length",
        max_length=max_length, return_tensors="np",
    )
    rejected_enc = tokenizer(
        rejected_texts, truncation=True, padding="max_length",
        max_length=max_length, return_tensors="np",
    )

    return Dataset.from_dict({
        "input_ids_chosen": chosen_enc["input_ids"].tolist(),
        "attention_mask_chosen": chosen_enc["attention_mask"].tolist(),
        "input_ids_rejected": rejected_enc["input_ids"].tolist(),
        "attention_mask_rejected": rejected_enc["attention_mask"].tolist(),
    })


def compute_pairwise_accuracy(trainer, eval_dataset) -> dict:
    """Compute pairwise accuracy: how often reward(chosen) > reward(rejected)."""
    model = trainer.model
    model.eval()
    device = next(model.parameters()).device

    correct = 0
    total = 0
    chosen_rewards = []
    rejected_rewards = []

    for i in range(len(eval_dataset)):
        row = eval_dataset[i]
        with torch.no_grad():
            c_ids = torch.tensor([row["input_ids_chosen"]], device=device)
            c_mask = torch.tensor([row["attention_mask_chosen"]], device=device)
            r_ids = torch.tensor([row["input_ids_rejected"]], device=device)
            r_mask = torch.tensor([row["attention_mask_rejected"]], device=device)

            c_reward = model(input_ids=c_ids, attention_mask=c_mask).logits.squeeze().item()
            r_reward = model(input_ids=r_ids, attention_mask=r_mask).logits.squeeze().item()

        chosen_rewards.append(c_reward)
        rejected_rewards.append(r_reward)
        if c_reward > r_reward:
            correct += 1
        total += 1

    return {
        "pairwise_accuracy": correct / total if total > 0 else 0.0,
        "mean_chosen_reward": float(np.mean(chosen_rewards)),
        "mean_rejected_reward": float(np.mean(rejected_rewards)),
        "reward_margin": float(np.mean(chosen_rewards) - np.mean(rejected_rewards)),
        "num_examples": total,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train a reward model on preference data.")
    parser.add_argument("--model_name", type=str, default="distilgpt2",
                        help="HF model to use as reward backbone")
    parser.add_argument("--max_length", type=int, default=256,
                        help="Max token length for inputs")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.5e-5,
                        help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save the reward model (default: outputs/reward_model)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"\nDevice: {device}")

    output_path = Path(args.output_dir) if args.output_dir else outputs_dir() / "reward_model"
    output_path.mkdir(parents=True, exist_ok=True)

    # ── Load tokenizer ──
    print(f"\nLoading tokenizer and model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # GPT-2 family doesn't have a pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Load model ──
    # num_labels=1 → single scalar reward output
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
    )
    # Set pad_token_id in model config
    model.config.pad_token_id = tokenizer.pad_token_id

    # ── Load datasets ──
    print("\nLoading preference datasets...")
    train_dataset = load_preference_dataset("train", tokenizer, args.max_length)
    val_dataset = load_preference_dataset("val", tokenizer, args.max_length)
    print(f"  Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # ── Training arguments ──
    # TODO: Adjust these if training is too slow or you see overfitting
    training_args_dict = dict(
        output_dir=str(output_path / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        logging_steps=5,
        logging_dir=str(output_path / "logs"),
        report_to="none",  # disable wandb/tensorboard for simplicity
        seed=args.seed,
        fp16=torch.cuda.is_available(),  # use fp16 on GPU for speed
        remove_unused_columns=False,  # RewardTrainer needs the custom columns
    )

    # Use RewardConfig if available (newer TRL), else fall back to TrainingArguments
    if _HAS_REWARD_CONFIG:
        training_args = RewardConfig(**training_args_dict)
    else:
        training_args = TrainingArguments(**training_args_dict)

    # ── Train ──
    print("\nStarting reward model training...")
    trainer = RewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )
    trainer.train()

    # ── Evaluate ──
    print("\nEvaluating on validation set...")
    eval_results = trainer.evaluate()
    print(f"  Eval results: {eval_results}")

    pairwise_results = compute_pairwise_accuracy(trainer, val_dataset)
    print(f"  Pairwise accuracy: {pairwise_results['pairwise_accuracy']:.2%}")
    print(f"  Mean chosen reward:  {pairwise_results['mean_chosen_reward']:.4f}")
    print(f"  Mean rejected reward: {pairwise_results['mean_rejected_reward']:.4f}")
    print(f"  Reward margin:       {pairwise_results['reward_margin']:.4f}")

    # ── Save ──
    print(f"\nSaving reward model to {output_path}")
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    # Save metrics
    metrics = {
        "training_args": {
            "model_name": args.model_name,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_length": args.max_length,
        },
        "eval_results": eval_results,
        "pairwise_results": pairwise_results,
    }
    save_json(metrics, output_path / "reward_model_metrics.json")

    print("\nReward model training complete!")
    print(f"  Model saved to: {output_path}")
    print(f"  Metrics saved to: {output_path / 'reward_model_metrics.json'}")


if __name__ == "__main__":
    main()
