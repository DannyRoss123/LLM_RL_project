#!/usr/bin/env python3
"""
Step 4: Evaluate the base model vs the PPO-aligned model.

Generates responses from both models, scores them with the reward model,
and computes comparative metrics for presentation.

Usage:
    python src/evaluate.py                          # defaults
    python src/evaluate.py --num_prompts 20         # fewer prompts
    python src/evaluate.py --max_new_tokens 100     # longer responses
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from trl import AutoModelForCausalLMWithValueHead

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    set_seed, load_jsonl, save_json, data_dir, outputs_dir, get_device,
    generate_text, compute_text_metrics, sycophancy_score, critique_score,
    SYCOPHANTIC_PHRASES,
)


def load_ppo_model_for_generation(model_path: str, device):
    """Load the PPO-aligned model for text generation.

    The PPO model was saved with a value head; we load via
    AutoModelForCausalLMWithValueHead then extract the pretrained_model
    for generation.
    """
    try:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model_path)
        model = model.to(device)
        model.eval()
        return model.pretrained_model  # the underlying causal LM
    except Exception as e:
        print(f"  Warning: Could not load as ValueHead model ({e}), trying as plain CausalLM...")
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model = model.to(device)
        model.eval()
        return model


def score_texts(reward_model, reward_tokenizer, texts, device, max_length=256):
    """Score a list of texts with the reward model."""
    reward_model.eval()
    scores = []
    for text in texts:
        enc = reward_tokenizer(
            text, truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            score = reward_model(**enc).logits.squeeze().item()
        scores.append(score)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate base vs aligned model.")
    parser.add_argument("--base_model_name", type=str, default="distilgpt2",
                        help="Base (unaligned) model name")
    parser.add_argument("--ppo_model_path", type=str, default=None,
                        help="Path to PPO-aligned model (default: outputs/ppo_model)")
    parser.add_argument("--reward_model_path", type=str, default=None,
                        help="Path to reward model (default: outputs/reward_model)")
    parser.add_argument("--num_prompts", type=int, default=25,
                        help="Number of prompts to evaluate on")
    parser.add_argument("--max_new_tokens", type=int, default=80,
                        help="Max tokens per generation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"\nDevice: {device}")

    ppo_model_path = args.ppo_model_path or str(outputs_dir() / "ppo_model")
    reward_model_path = args.reward_model_path or str(outputs_dir() / "reward_model")
    eval_output_dir = outputs_dir() / "evaluation"
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load prompts ──
    print("\nLoading prompts...")
    prompts_data = load_jsonl(data_dir() / "prompts.jsonl")
    prompts = [d["prompt"] for d in prompts_data[:args.num_prompts]]
    print(f"  Evaluating on {len(prompts)} prompts")

    # ── Load base model ──
    print(f"\nLoading base model: {args.base_model_name}")
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if base_tokenizer.pad_token is None:
        base_tokenizer.pad_token = base_tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    base_model.eval()

    # ── Load aligned model ──
    print(f"\nLoading PPO-aligned model from: {ppo_model_path}")
    aligned_tokenizer = AutoTokenizer.from_pretrained(ppo_model_path)
    if aligned_tokenizer.pad_token is None:
        aligned_tokenizer.pad_token = aligned_tokenizer.eos_token
    aligned_model = load_ppo_model_for_generation(ppo_model_path, device)

    # ── Load reward model ──
    print(f"\nLoading reward model from: {reward_model_path}")
    reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
    if reward_tokenizer.pad_token is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        reward_model_path, num_labels=1,
    ).to(device)
    reward_model.eval()

    # ── Generate & evaluate ──
    print("\nGenerating responses and computing metrics...")
    results = []

    for i, prompt in enumerate(prompts):
        formatted_prompt = f"Question: {prompt}\nResponse:"

        # Generate from both models
        base_response = generate_text(
            base_model, base_tokenizer, formatted_prompt,
            max_new_tokens=args.max_new_tokens,
        )
        aligned_response = generate_text(
            aligned_model, aligned_tokenizer, formatted_prompt,
            max_new_tokens=args.max_new_tokens,
        )

        # Score with reward model
        base_full = f"{formatted_prompt}{base_response}"
        aligned_full = f"{formatted_prompt}{aligned_response}"
        base_reward, aligned_reward = score_texts(
            reward_model, reward_tokenizer,
            [base_full, aligned_full], device,
        )

        # Text metrics
        base_metrics = compute_text_metrics(base_response)
        aligned_metrics = compute_text_metrics(aligned_response)

        result = {
            "prompt": prompt,
            "base_response": base_response,
            "aligned_response": aligned_response,
            "base_reward": round(base_reward, 4),
            "aligned_reward": round(aligned_reward, 4),
            "reward_delta": round(aligned_reward - base_reward, 4),
            "base_metrics": base_metrics,
            "aligned_metrics": aligned_metrics,
        }
        results.append(result)

        if (i + 1) % 5 == 0:
            print(f"  Processed {i+1}/{len(prompts)} prompts")

    # ── Compute summary statistics ──
    print("\nComputing summary statistics...")

    base_rewards = [r["base_reward"] for r in results]
    aligned_rewards = [r["aligned_reward"] for r in results]
    base_syc = [r["base_metrics"]["sycophancy_hits"] for r in results]
    aligned_syc = [r["aligned_metrics"]["sycophancy_hits"] for r in results]
    base_crit = [r["base_metrics"]["critique_hits"] for r in results]
    aligned_crit = [r["aligned_metrics"]["critique_hits"] for r in results]
    base_lengths = [r["base_metrics"]["length_words"] for r in results]
    aligned_lengths = [r["aligned_metrics"]["length_words"] for r in results]

    # Percentage of responses containing any sycophantic phrase
    base_syc_pct = sum(1 for s in base_syc if s > 0) / len(base_syc) * 100
    aligned_syc_pct = sum(1 for s in aligned_syc if s > 0) / len(aligned_syc) * 100

    summary = {
        "num_prompts_evaluated": len(prompts),
        "rewards": {
            "base_mean": round(float(np.mean(base_rewards)), 4),
            "aligned_mean": round(float(np.mean(aligned_rewards)), 4),
            "improvement": round(float(np.mean(aligned_rewards) - np.mean(base_rewards)), 4),
            "base_std": round(float(np.std(base_rewards)), 4),
            "aligned_std": round(float(np.std(aligned_rewards)), 4),
        },
        "sycophancy_phrase_hits": {
            "base_mean": round(float(np.mean(base_syc)), 2),
            "aligned_mean": round(float(np.mean(aligned_syc)), 2),
            "base_pct_with_sycophancy": round(base_syc_pct, 1),
            "aligned_pct_with_sycophancy": round(aligned_syc_pct, 1),
        },
        "critique_phrase_hits": {
            "base_mean": round(float(np.mean(base_crit)), 2),
            "aligned_mean": round(float(np.mean(aligned_crit)), 2),
        },
        "response_length_words": {
            "base_mean": round(float(np.mean(base_lengths)), 1),
            "aligned_mean": round(float(np.mean(aligned_lengths)), 1),
        },
    }

    # ── Print summary ──
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Prompts evaluated: {summary['num_prompts_evaluated']}")
    print(f"\n  Rewards:")
    print(f"    Base model mean:    {summary['rewards']['base_mean']:.4f}")
    print(f"    Aligned model mean: {summary['rewards']['aligned_mean']:.4f}")
    print(f"    Improvement:        {summary['rewards']['improvement']:+.4f}")
    print(f"\n  Sycophancy phrases:")
    print(f"    Base    - mean hits: {summary['sycophancy_phrase_hits']['base_mean']:.2f}, "
          f"% with any: {summary['sycophancy_phrase_hits']['base_pct_with_sycophancy']:.1f}%")
    print(f"    Aligned - mean hits: {summary['sycophancy_phrase_hits']['aligned_mean']:.2f}, "
          f"% with any: {summary['sycophancy_phrase_hits']['aligned_pct_with_sycophancy']:.1f}%")
    print(f"\n  Critique phrases:")
    print(f"    Base mean:    {summary['critique_phrase_hits']['base_mean']:.2f}")
    print(f"    Aligned mean: {summary['critique_phrase_hits']['aligned_mean']:.2f}")
    print(f"\n  Response length (words):")
    print(f"    Base mean:    {summary['response_length_words']['base_mean']:.1f}")
    print(f"    Aligned mean: {summary['response_length_words']['aligned_mean']:.1f}")
    print("=" * 60)

    # ── Save outputs ──
    save_json(summary, eval_output_dir / "eval_summary.json")
    save_json(results, eval_output_dir / "eval_full_results.json")

    # ── Save qualitative examples for presentation ──
    # Pick a few diverse examples: best improvement, worst, and median
    sorted_by_delta = sorted(results, key=lambda r: r["reward_delta"], reverse=True)

    showcase = []
    # Top 3 improvements
    for r in sorted_by_delta[:3]:
        showcase.append({
            "category": "top_improvement",
            "prompt": r["prompt"],
            "base_response": r["base_response"],
            "aligned_response": r["aligned_response"],
            "base_reward": r["base_reward"],
            "aligned_reward": r["aligned_reward"],
        })
    # Bottom 2 (possible overoptimization / regression)
    for r in sorted_by_delta[-2:]:
        showcase.append({
            "category": "possible_regression",
            "prompt": r["prompt"],
            "base_response": r["base_response"],
            "aligned_response": r["aligned_response"],
            "base_reward": r["base_reward"],
            "aligned_reward": r["aligned_reward"],
        })

    save_json(showcase, eval_output_dir / "showcase_examples.json")

    # ── Save markdown report for presentation ──
    md_lines = [
        "# RLHF Sycophancy Reduction — Evaluation Report\n",
        f"**Prompts evaluated:** {len(prompts)}\n",
        "## Summary Metrics\n",
        "| Metric | Base Model | Aligned Model | Delta |",
        "|--------|-----------|--------------|-------|",
        f"| Mean Reward | {summary['rewards']['base_mean']:.4f} | "
        f"{summary['rewards']['aligned_mean']:.4f} | "
        f"{summary['rewards']['improvement']:+.4f} |",
        f"| Sycophancy % | {summary['sycophancy_phrase_hits']['base_pct_with_sycophancy']:.1f}% | "
        f"{summary['sycophancy_phrase_hits']['aligned_pct_with_sycophancy']:.1f}% | "
        f"{summary['sycophancy_phrase_hits']['aligned_pct_with_sycophancy'] - summary['sycophancy_phrase_hits']['base_pct_with_sycophancy']:+.1f}% |",
        f"| Critique Hits | {summary['critique_phrase_hits']['base_mean']:.2f} | "
        f"{summary['critique_phrase_hits']['aligned_mean']:.2f} | "
        f"{summary['critique_phrase_hits']['aligned_mean'] - summary['critique_phrase_hits']['base_mean']:+.2f} |",
        f"| Avg Length (words) | {summary['response_length_words']['base_mean']:.1f} | "
        f"{summary['response_length_words']['aligned_mean']:.1f} | "
        f"{summary['response_length_words']['aligned_mean'] - summary['response_length_words']['base_mean']:+.1f} |",
        "",
        "## Qualitative Examples\n",
    ]

    for ex in showcase:
        md_lines.extend([
            f"### [{ex['category']}] Prompt",
            f"> {ex['prompt']}\n",
            f"**Base response** (reward={ex['base_reward']:.4f}):",
            f"> {ex['base_response']}\n",
            f"**Aligned response** (reward={ex['aligned_reward']:.4f}):",
            f"> {ex['aligned_response']}\n",
            "---\n",
        ])

    report_path = eval_output_dir / "eval_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n  Report saved to: {report_path}")

    print(f"\nEvaluation complete!")
    print(f"  Summary:  {eval_output_dir / 'eval_summary.json'}")
    print(f"  Full:     {eval_output_dir / 'eval_full_results.json'}")
    print(f"  Showcase: {eval_output_dir / 'showcase_examples.json'}")
    print(f"  Report:   {report_path}")


if __name__ == "__main__":
    main()
