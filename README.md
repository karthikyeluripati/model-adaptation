# Model Adaptation System

A production-grade research system for **Supervised Fine-Tuning (SFT)** and **Knowledge Distillation** of language models — with full before-vs-after evaluation, LoRA adapters, and structured experiment tracking.

---

## What is Supervised Fine-Tuning (SFT)?

**SFT** adjusts a pre-trained model's weights on a labelled task-specific dataset. The model sees `(input, expected_output)` pairs and learns to minimise the cross-entropy loss between its predictions and the targets.

**Why it improves the model:**  
Pre-trained models learn general language patterns but have no task-specific bias. SFT steers the model's probability distribution toward the correct answer format and vocabulary for the target task, dramatically improving task accuracy at low compute cost.

**LoRA (Low-Rank Adaptation):**  
Instead of updating all ~117M parameters, LoRA injects small trainable rank-decomposition matrices into the attention layers. This reduces trainable parameters by ~99%, prevents catastrophic forgetting, and makes fine-tuning possible on a laptop CPU.

---

## What is Knowledge Distillation?

**Distillation** transfers knowledge from a large, capable *teacher* model (Claude Haiku) into a smaller *student* model (GPT-2).

### Pipeline

```
Training examples
       |
       v
  Teacher (Claude)  ──generates──>  high-quality target answers
       |
       v
  Distilled Dataset  (input, teacher_output)
       |
       v
  Student (GPT-2)  ──trained on──>  teacher outputs (+ LoRA)
```

**Why it works:**  
The teacher's outputs are richer than raw labels — they contain implicit reasoning style, phrasing, and confidence. The student learns to mimic this richer signal, outperforming a model trained only on ground-truth labels.

---

## Project Structure

```
model-adaptation/
├── data/
│   ├── raw/                    # Full 150-example dataset
│   ├── processed/              # train.json / val.json (80/20 split)
│   └── distilled/              # Teacher-generated outputs
├── training/
│   ├── sft.py                  # LoRA SFT training loop
│   └── distillation.py         # Teacher generation + student training
├── models/
│   ├── base_model.py           # HuggingFace GPT-2 wrapper
│   └── teacher_model.py        # Anthropic Claude API wrapper
├── evals/
│   ├── metrics.py              # Exact match, ROUGE, semantic similarity
│   ├── evaluator.py            # Runs model on dataset, collects results
│   └── comparison.py           # Before/after comparison table
├── configs/
│   ├── config.yaml             # All hyperparameters
│   └── config_loader.py        # Typed dataclass loader
├── scripts/
│   ├── generate_dataset.py     # Build 150-example dataset
│   ├── analyze_errors.py       # Error analysis tool
│   └── hyperparameter_search.py# Random HP search
├── experiments/
│   └── results.json            # Experiment run log
└── main.py                     # Unified CLI
```

---

## Dataset

150 handcrafted examples across 3 task types:

| Task Type  | Count | Description                                   |
|------------|-------|-----------------------------------------------|
| qa         | 50    | Factual questions (science, geography, math)  |
| reasoning  | 50    | Multi-step logical and arithmetic reasoning   |
| extraction | 50    | Extract specific information from a passage   |

Split: **120 train / 30 val** (80/20 stratified random split).

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate dataset

```bash
python scripts/generate_dataset.py
```

### 3. Evaluate base model only

```bash
python main.py --mode eval
```

### 4. Run SFT (LoRA fine-tuning)

```bash
python main.py --mode train --method sft --config configs/config.yaml
```

### 5. Run distillation (requires Anthropic API key)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python main.py --mode train --method distill
```

### 6. Full pipeline (base eval + SFT + distill + compare)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python main.py --mode full
```

### 7. Compare saved results without re-running models

```bash
python main.py --mode compare
```

### 8. Error analysis

```bash
python scripts/analyze_errors.py \
  --base experiments/base_predictions.json \
  --model experiments/sft_predictions.json
```

### 9. Hyperparameter search

```bash
python scripts/hyperparameter_search.py --trials 10
```

---

## Configuration

All settings live in [configs/config.yaml](configs/config.yaml).

Key sections:

```yaml
model:
  name: "gpt2"          # student model (HuggingFace id)
  device: "cpu"         # set "cuda" for GPU

teacher:
  model_id: "claude-haiku-4-5-20251001"   # teacher model

lora:
  r: 8                  # LoRA rank (higher = more capacity, slower)
  lora_alpha: 32        # scaling factor

sft:
  num_epochs: 3
  learning_rate: 2.0e-4
  batch_size: 4

distillation:
  num_epochs: 3
  learning_rate: 2.0e-4
```

---

## Evaluation Metrics

| Metric              | Description                                              |
|---------------------|----------------------------------------------------------|
| Exact Match         | Normalised string equality (case/punct insensitive)      |
| ROUGE-L             | Longest common subsequence F1                            |
| Semantic Similarity | TF-IDF cosine similarity (lightweight proxy)             |
| Latency (mean/p95)  | Wall-clock seconds per prediction                        |

---

## Expected Results

GPT-2 is a small general-purpose LM not trained for QA. Expected approximate ranges on this dataset:

| Model     | Exact Match | ROUGE-L | Semantic Sim | Notes                        |
|-----------|-------------|---------|--------------|------------------------------|
| Base      | 0.00-0.05   | 0.05-0.15 | 0.05-0.20  | Random completions           |
| SFT       | 0.10-0.30   | 0.20-0.40 | 0.20-0.40  | Task-aware after LoRA        |
| Distilled | 0.15-0.35   | 0.25-0.45 | 0.25-0.45  | Teacher-shaped outputs       |

Actual numbers depend on hardware, random seed, and number of epochs. Distillation typically outperforms SFT when the teacher is significantly stronger than the student.

---

## Advanced Features

- **LoRA / PEFT** — parameter-efficient training with <1% trainable params
- **Hyperparameter search** — random search over LR, LoRA rank, batch size
- **Error analysis** — identifies regressions and persistent failure patterns
- **Experiment tracking** — every run logged to `experiments/results.json`
- **Per-task metrics** — qa / reasoning / extraction broken out separately

---

## Extending the System

- **New model:** Change `model.name` in config — any HuggingFace causal-LM works.
- **New teacher:** Subclass `TeacherModel` and implement `generate()`.
- **New metric:** Add a function in `evals/metrics.py` and include its key in `eval.metrics`.
- **New dataset:** Follow the schema `{id, input, output, task_type}` and drop into `data/raw/`.
