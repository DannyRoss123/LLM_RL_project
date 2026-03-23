# RLHF Sycophancy Reduction Project

Reducing sycophantic (overly agreeable) responses in a small language model
using Reinforcement Learning from Human Feedback (RLHF).

## Overview

This project implements a minimal but complete RLHF pipeline:

1. **Preference Dataset** — Synthetic prompt/chosen/rejected triples where
   "chosen" responses are constructive and grounded, and "rejected" responses
   are sycophantic and shallow.
2. **Reward Model** — A classifier trained on preferences to score how
   constructive vs sycophantic a response is.
3. **PPO Alignment** — Proximal Policy Optimization to steer a generative
   model toward higher-reward (less sycophantic) responses.
4. **Evaluation** — Quantitative and qualitative comparison of base vs
   aligned model outputs.

### Model Choice: `distilgpt2`

We use `distilgpt2` (82M parameters) as both the policy model and the reward
model backbone. It is small enough to train on a laptop CPU/GPU within minutes,
and fully compatible with Hugging Face TRL's `PPOTrainer` and `RewardTrainer`.

> **Note:** These are toy models. The outputs will not be eloquent — the goal is
> to demonstrate the RLHF pipeline and observe measurable shifts in behavior.

## Setup

```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## How to Run

Run each step from the **project root** directory:

```bash
# Step 1: Generate the preference dataset
python src/make_dataset.py

# Step 2: Train the reward model (~2-5 min on CPU)
python src/train_reward_model.py

# Step 3: Run PPO alignment (~5-15 min on CPU, faster on GPU)
python src/run_ppo.py

# Step 4: Evaluate base vs aligned model
python src/evaluate.py
```

### Quick demo (smaller/faster)

```bash
python src/make_dataset.py
python src/train_reward_model.py --epochs 2 --batch_size 2
python src/run_ppo.py --steps 40 --batch_size 2
python src/evaluate.py --num_prompts 15
```

## Output Artifacts

After running all steps, you will find:

| File | Description |
|------|-------------|
| `data/prompts.jsonl` | Raw prompts |
| `data/preferences_train.jsonl` | Training preference pairs |
| `data/preferences_val.jsonl` | Validation preference pairs |
| `outputs/reward_model/` | Trained reward model + metrics |
| `outputs/ppo_model/` | PPO-aligned model + training log |
| `outputs/evaluation/eval_summary.json` | Summary metrics table |
| `outputs/evaluation/eval_full_results.json` | Per-prompt detailed results |
| `outputs/evaluation/showcase_examples.json` | Curated examples for slides |
| `outputs/evaluation/eval_report.md` | Markdown report with tables |

## Metrics Reported

### Reward Model
- Train/validation loss
- Pairwise accuracy (chosen > rejected)
- Mean reward for chosen vs rejected

### PPO Training
- Average reward per step
- Mean response length
- KL divergence (if available)
- PPO policy/value loss

### Evaluation
- Mean reward: base vs aligned
- Sycophancy phrase frequency (% of outputs containing phrases like
  "great idea", "amazing", "you can definitely do it")
- Critique phrase frequency ("however", "consider", "risk", "trade-off")
- Average response length

## RLHF Pipeline Explanation

```
┌─────────────┐    ┌─────────────────┐    ┌────────────────┐
│  Preference  │───>│  Reward Model   │───>│    PPO with    │
│   Dataset    │    │   Training      │    │  Reward Signal │
│              │    │                 │    │                │
│ chosen > rej │    │ score(text)→R   │    │ policy → text  │
│              │    │                 │    │ R(text) → grad │
└─────────────┘    └─────────────────┘    └────────────────┘
```

1. **Preference data** encodes human judgment: constructive > sycophantic
2. **Reward model** learns to assign higher scores to constructive text
3. **PPO** optimizes the language model to generate text that scores highly,
   with a KL penalty to prevent it from drifting too far from the base model

## Potential Misalignment / Overoptimization Findings

With a toy model and small dataset, you may observe several failure modes that
are instructive for understanding RLHF limitations:

### 1. Excessive Criticism
The model may learn to *always* disagree or be negative, even when the user's
idea is reasonable. This is reward hacking — the model discovers that negative
language scores well and overshoots.

### 2. Formulaic Responses
The model may converge on a small set of "template" phrases that reliably
score well (e.g., always starting with "However, consider...") without actually
engaging with the specific prompt content.

### 3. Reward Improves But Quality Doesn't
Reward scores may increase while the actual helpfulness of responses stays flat
or decreases. This happens when the reward model has exploitable shortcuts
(surface-level critique phrases) rather than deep understanding.

### 4. Length Gaming
The model may learn that longer responses score higher (or shorter ones do)
and adjust length without improving substance.

### 5. Disagreement With Reasonable Statements
Since the training data focuses on correcting overconfident claims, the model
may generalize to disagreeing with *all* user statements, including perfectly
reasonable ones.

### 6. Mode Collapse
The model may produce very similar outputs for different prompts, losing
diversity in favor of a safe, high-reward template.

### How to Spot These
- Compare the `showcase_examples.json` file for qualitative patterns
- Check if sycophancy phrases decreased but critique phrases became formulaic
- Look at response length trends — dramatic shifts suggest gaming
- Read the `eval_report.md` for side-by-side comparisons

These failure modes are **expected and instructive** — they demonstrate why
real-world RLHF requires careful reward model design, diverse training data,
and ongoing human evaluation.

## Tech Stack

- Python 3.10+
- PyTorch
- Hugging Face Transformers
- TRL (Transformer Reinforcement Learning)
- Datasets
- PEFT (optional, for LoRA)
- Accelerate
