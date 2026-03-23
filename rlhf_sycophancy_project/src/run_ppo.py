#!/usr/bin/env python3
"""
Step 3: Run PPO to align the policy model using the trained reward model.

Loads a small causal LM (gpt2/distilgpt2), the trained reward model,
and optimizes the policy via PPO to produce less sycophantic responses.

Usage:
    python src/run_ppo.py                                  # defaults
    python src/run_ppo.py --ppo_epochs 2 --steps 50        # faster run
    python src/run_ppo.py --model_name gpt2 --use_peft     # with LoRA
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead

# Optional: PEFT/LoRA support
try:
    from peft import LoraConfig, get_peft_model, TaskType
    _HAS_PEFT = True
except ImportError:
    _HAS_PEFT = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    set_seed, load_jsonl, save_json, data_dir, outputs_dir, get_device,
)


# ──────────────────────────────────────────────────────────────────────────────
# Reward scoring helper
# ──────────────────────────────────────────────────────────────────────────────

def score_with_reward_model(
    reward_model, reward_tokenizer, texts: list[str], device, max_length: int = 256
) -> list[float]:
    """Score a batch of texts using the reward model."""
    reward_model.eval()
    encodings = reward_tokenizer(
        texts, truncation=True, padding=True,
        max_length=max_length, return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = reward_model(**encodings)
    return outputs.logits.squeeze(-1).tolist()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run PPO alignment with a reward model.")
    parser.add_argument("--model_name", type=str, default="distilgpt2",
                        help="Base policy model name")
    parser.add_argument("--reward_model_path", type=str, default=None,
                        help="Path to trained reward model (default: outputs/reward_model)")
    parser.add_argument("--steps", type=int, default=80,
                        help="Total PPO optimization steps (batches)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="PPO batch size (number of prompts per step)")
    parser.add_argument("--mini_batch_size", type=int, default=2,
                        help="PPO mini-batch size for gradient updates")
    parser.add_argument("--ppo_epochs", type=int, default=2,
                        help="Number of PPO epochs per batch")
    parser.add_argument("--lr", type=float, default=1.5e-5,
                        help="Learning rate for PPO")
    parser.add_argument("--kl_penalty", type=str, default="kl",
                        help="KL penalty type: 'kl' or 'abs' or 'mse'")
    parser.add_argument("--init_kl_coef", type=float, default=0.2,
                        help="Initial KL coefficient")
    parser.add_argument("--max_new_tokens", type=int, default=80,
                        help="Max tokens to generate per response")
    parser.add_argument("--use_peft", action="store_true",
                        help="Use LoRA/PEFT for parameter-efficient training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save the aligned model (default: outputs/ppo_model)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"\nDevice: {device}")

    reward_model_path = args.reward_model_path or str(outputs_dir() / "reward_model")
    output_path = Path(args.output_dir) if args.output_dir else outputs_dir() / "ppo_model"
    output_path.mkdir(parents=True, exist_ok=True)

    # ── Load prompts ──
    print("\nLoading prompts...")
    prompts_data = load_jsonl(data_dir() / "prompts.jsonl")
    all_prompts = [d["prompt"] for d in prompts_data]
    print(f"  Loaded {len(all_prompts)} prompts")

    # ── Load policy tokenizer & model ──
    print(f"\nLoading policy model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"  # Important for generation with batched inputs

    # Optional: apply LoRA
    lora_config = None
    if args.use_peft:
        if not _HAS_PEFT:
            print("WARNING: --use_peft specified but peft not installed. Skipping LoRA.")
        else:
            print("  Using LoRA for parameter-efficient training")
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["c_attn"],  # GPT-2 attention projection
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )

    # PPOTrainer wraps the model with a value head
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_name,
        peft_config=lora_config,
    )

    # ── Load reward model ──
    print(f"\nLoading reward model from: {reward_model_path}")
    reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
    if reward_tokenizer.pad_token is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        reward_model_path, num_labels=1,
    ).to(device)
    reward_model.eval()
    print("  Reward model loaded.")

    # ── PPO config ──
    # TODO: Tweak these if training is unstable or too slow
    ppo_config = PPOConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        ppo_epochs=args.ppo_epochs,
        init_kl_coef=args.init_kl_coef,
        kl_penalty=args.kl_penalty,
        log_with=None,  # no wandb/tensorboard
        seed=args.seed,
    )

    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        tokenizer=tokenizer,
    )

    # ── PPO training loop ──
    print(f"\nStarting PPO training for {args.steps} steps...")
    print(f"  Batch size: {args.batch_size}, Mini-batch: {args.mini_batch_size}")
    print(f"  PPO epochs per step: {args.ppo_epochs}")
    print(f"  KL coef: {args.init_kl_coef}, KL penalty: {args.kl_penalty}")

    training_log = []
    step_rewards = []
    step_lengths = []
    start_time = time.time()

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "pad_token_id": tokenizer.pad_token_id,
    }

    for step in range(args.steps):
        # Sample a batch of prompts (cycle through if we run out)
        batch_prompts = []
        for i in range(args.batch_size):
            idx = (step * args.batch_size + i) % len(all_prompts)
            batch_prompts.append(all_prompts[idx])

        # Tokenize prompts
        prompt_prefix = "Question: "
        formatted_prompts = [f"{prompt_prefix}{p}\nResponse:" for p in batch_prompts]
        prompt_tensors = [
            tokenizer.encode(p, return_tensors="pt", truncation=True, max_length=128).squeeze(0)
            for p in formatted_prompts
        ]

        # Generate responses
        response_tensors = []
        for pt in prompt_tensors:
            pt_device = pt.to(device)
            gen_output = ppo_trainer.model.generate(
                pt_device.unsqueeze(0), **generation_kwargs
            )
            # Extract only the response part
            response_tensors.append(gen_output.squeeze(0)[len(pt):])

        # Decode responses for reward scoring
        responses_text = [
            tokenizer.decode(r, skip_special_tokens=True) for r in response_tensors
        ]

        # Build full text for reward model: "Question: ...\nResponse: ..."
        full_texts = [
            f"{fp}{rt}" for fp, rt in zip(formatted_prompts, responses_text)
        ]

        # Score with reward model
        rewards_float = score_with_reward_model(
            reward_model, reward_tokenizer, full_texts, device
        )
        reward_tensors = [torch.tensor(r, dtype=torch.float32) for r in rewards_float]

        # PPO step
        stats = ppo_trainer.step(prompt_tensors, response_tensors, reward_tensors)

        # Log
        mean_reward = np.mean(rewards_float)
        mean_length = np.mean([len(r) for r in response_tensors])
        step_rewards.append(mean_reward)
        step_lengths.append(mean_length)

        log_entry = {
            "step": step,
            "mean_reward": float(mean_reward),
            "mean_response_length": float(mean_length),
        }
        # Extract PPO stats if available
        for key in ["objective/kl", "ppo/mean_non_score_reward",
                     "ppo/loss/policy", "ppo/loss/value"]:
            if key in stats:
                val = stats[key]
                if hasattr(val, 'item'):
                    val = val.item()
                log_entry[key] = float(val)

        training_log.append(log_entry)

        if step % 5 == 0 or step == args.steps - 1:
            elapsed = time.time() - start_time
            kl_str = f", KL={log_entry.get('objective/kl', 'N/A'):.4f}" if 'objective/kl' in log_entry else ""
            print(f"  Step {step:3d}/{args.steps} | "
                  f"reward={mean_reward:.4f} | "
                  f"len={mean_length:.0f}{kl_str} | "
                  f"elapsed={elapsed:.1f}s")

    total_time = time.time() - start_time
    print(f"\nPPO training complete in {total_time:.1f}s")

    # ── Save model ──
    print(f"\nSaving aligned model to {output_path}")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    # ── Save training metrics ──
    ppo_metrics = {
        "config": {
            "model_name": args.model_name,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "mini_batch_size": args.mini_batch_size,
            "ppo_epochs": args.ppo_epochs,
            "lr": args.lr,
            "init_kl_coef": args.init_kl_coef,
            "max_new_tokens": args.max_new_tokens,
            "use_peft": args.use_peft,
        },
        "summary": {
            "total_steps": args.steps,
            "total_time_seconds": total_time,
            "final_mean_reward": float(step_rewards[-1]) if step_rewards else 0.0,
            "mean_reward_first_10": float(np.mean(step_rewards[:10])) if len(step_rewards) >= 10 else 0.0,
            "mean_reward_last_10": float(np.mean(step_rewards[-10:])) if len(step_rewards) >= 10 else 0.0,
        },
        "training_log": training_log,
    }
    save_json(ppo_metrics, output_path / "ppo_metrics.json")

    print(f"\nSummary:")
    print(f"  Mean reward (first 10 steps): {ppo_metrics['summary']['mean_reward_first_10']:.4f}")
    print(f"  Mean reward (last 10 steps):  {ppo_metrics['summary']['mean_reward_last_10']:.4f}")
    print(f"  Model saved to: {output_path}")
    print(f"  Metrics saved to: {output_path / 'ppo_metrics.json'}")


if __name__ == "__main__":
    main()
