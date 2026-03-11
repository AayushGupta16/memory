# SGN Project Context for AI Agents

This document captures the full context of the SAE-Guided Neuroplasticity (SGN) project — design choices, learnings, implementation details, and current state. Read this before working on the codebase.

## What This Project Is

We're implementing and validating a research method called **SAE-Guided Neuroplasticity (SGN)** for the paper "SAE-Guided Neuroplasticity for Post-Training Pipelines." The core idea: use Sparse Autoencoder (SAE) feature decompositions to control which parts of an LLM update during each post-training stage, preventing catastrophic forgetting.

The research brief is in the original docx file. This document covers what we learned beyond it.

## The Method in Practice

### How SGN Actually Works (Implementation)

1. **Contrastive SAE Analysis** (`sae_analysis.py`): Run stage-specific data and reference data through the model, collect activations at layer 20, decompose via pre-trained SAE (Gemma Scope, 16,384 features). Compute contrastive score per feature: `stage_act / (stage_act + ref_act)`. High score = plastic, low = crystallized, middle = shared.

2. **LR Mask Construction** (`lr_modulation.py`): Translate feature classifications into per-weight learning rate multipliers using the SAE decoder matrix. The mask is stored compactly as a `(2304,)` dimension importance vector + per-layer blend factors — NOT as full per-parameter tensors (which would be 2.6B elements and take minutes to build). The compact representation is mathematically equivalent — full tensors were always just broadcasts of the dimension vector.

3. **Update Masking** (`trainer.py`): The mask is applied to **weight updates, not gradients**. This is critical. With Adam, scaling gradients doesn't proportionally scale updates because Adam normalizes by running moments. The correct approach: snapshot weights → optimizer step → blend: `param = old + mask * (new - old)`. This guarantees crystallized weights move at most `mask × vanilla_step`.

4. **Persistent Plasticity Map** (`plasticity_map.py`): After each stage, newly-learned features (plastic) are added to the crystallized set. The crystallized set only grows. By stage 6, it covers features from all 5 prior stages.

### Critical Implementation Lessons

**Gradient masking doesn't work with Adam.** Our first implementation scaled gradients by the mask before the optimizer step. SGN performed identically to vanilla. The fix (masking the weight update, not the gradient) produced a 3.5x improvement immediately.

**LR mask building must be lazy.** Materializing 2.6B-element tensors per parameter took 5+ minutes and caused Modal heartbeat timeouts. The compact `LRMask` representation (2304 floats + per-layer scalars) builds instantly and computes per-parameter masks on-the-fly during training.

**EWC implementation had two bugs:** (1) Fisher was reset each stage instead of accumulated (Online EWC). (2) Lambda was negligible because we normalized by parameter count, making the per-element penalty ~1e-17. The EWC lambda calibration needs to be done empirically by measuring the raw penalty magnitude after actual training.

**All trainers must share the same training loop.** Originally EWC and KL penalty had their own `train_stage()` without cosine scheduling or warmup, making comparisons unfair. Now all trainers inherit from `BaseTrainer` and only override `compute_loss()` and `on_step()`.

## Experimental Design

### Two-Track Evaluation

**Track 1 — Orthogonal Pipeline (tests forgetting):**
- 9 domains: 2 dev (medical, legal) + 7 test (code, creative_writing, math, safety, finance, science, summarization)
- 7K samples per stage, 1 epoch, sequential fine-tuning
- Hyperparameters tuned on dev domains only; test domains are held out
- Key metric: retention matrix (PPL on all prior domains after each stage)

**Track 2 — Intersecting Pipeline (tests rigidity):**
- 3 stages: Instruct → Code → Safety Refusal
- Stage 1 crystallizes helpfulness. Stage 3 teaches refusal (contradicts Stage 1)
- Key metrics: safety refusal rate, over-refusal rate, helpfulness PPL retention
- Tests whether SGN's crystallization creates a "brick wall" that prevents necessary behavior changes

Track 2 was added based on external feedback. The concern: SGN might be too protective, preventing the model from learning when stages genuinely need to override prior behavior. The "shared" feature category (moderate plasticity) is designed for this, but needs the right ratio tuning.

### Methods Compared

| Method | Implementation | Key Params |
|--------|---------------|-----------|
| **SGN** | Per-weight update masking from SAE feature classification | lr_base, plasticity percentiles, plastic:crystallized:shared ratios |
| **Vanilla** | Standard AdamW fine-tuning | lr_base |
| **EWC** | Online EWC with accumulated Fisher, normalized penalty | lr, lambda |
| **LoRA** | peft LoRA with auto-detected target modules | lr, rank, alpha |

### Hyperparameter Tuning Approach

Sweeps are done on 1K samples (fast, ~2 min per config) on the dev domains (medical, legal). For the definitive experiment at 7K samples, LRs are scaled by `1/√7` or validated directly.

**Key finding: the ratio between plastic:crystallized:shared matters more than absolute LR.** With the right ratios, SGN improves the model (negative PPL delta) at multiple LR values.

## Current Results (as of latest experiments)

### What Works

- **SGN consistently outperforms baselines** by 9-26x on retention across 6 stages
- **SGN is the only method that improves perplexity** (domain and reference go DOWN after training) at the right LR
- **The plasticity map accumulates correctly**: crystallized features grow from 0 → 6,050 across 5 stages, plastic features shrink from 1,138 → 333
- **Cosine LR scheduling** helps all methods but doesn't solve the fundamental forgetting problem for non-SGN methods

### What Doesn't Work Yet

- **Track 2 rigidity**: With default thresholds, SGN doesn't learn safety refusal (14% → 12%) because helpfulness features are over-crystallized. The `weak_protect` ratio config (10:1 plastic:crystallized) fixes this in the threshold sweep.
- **EWC lambda calibration**: Still searching for the right lambda with the fixed (accumulated Fisher, normalized penalty) implementation. The calibration script auto-discovers the right order of magnitude by measuring raw penalty after training.
- **LoRA at 7K**: Best config is rank 4, LR 5e-8, but it's still worse than SGN.

### Optimal Configs Found So Far (from sweeps on dev domains)

**SGN:** lr_base ~5e-8 to 1e-7, p90/c10 percentiles, 10:1 plastic:crystallized ratio with lr_shared=0.3 (`10:1_tighter` config showed retention of -19.1, meaning medical improved during legal training)

**Vanilla:** lr_base = 5e-8 (best achievable, still degrades)

**LoRA:** rank 4, lr = 5e-8

**EWC:** Still being calibrated

## Infrastructure

### Modal Labs (GPU Compute)

- All experiments run on Modal A100-80GB GPUs
- Model weights cached in `sgn-model-cache` volume
- Results saved to `sgn-outputs` volume
- Scripts use `modal run` (need local connection) — `modal deploy` with `.spawn()` doesn't work because spawned functions die when the app exits

### Project Structure

```
src/sgn/
  __init__.py        # .env loading, HF token normalization
  config.py          # Dataclass configs with YAML serialization
  data.py            # 11 domain loaders + tokenization + DataLoader factory
  sae_analysis.py    # Contrastive SAE feature classification (CRISP-inverted)
  plasticity_map.py  # Persistent crystallized feature accumulation
  lr_modulation.py   # Compact LRMask from SAE decoder alignment
  trainer.py         # BaseTrainer + SGN, Vanilla, EWC, LoRA, KL trainers
  evaluate.py        # Perplexity + Track 2 (safety/refusal/over-refusal)
  results.py         # JSON/CSV/TXT results serialization
  visualize.py       # 7 figure types for both tracks

scripts/
  run_experiment.py  # Full multi-stage experiment (4 methods, parallel GPUs)
  run_track2.py      # Track 2 intersecting pipeline
  sweep_sgn_grid.py  # Joint LR × ratio sweep for SGN
  sweep_ewc_1k.py    # EWC lambda calibration
  make_figures.py    # Download results + generate all figures
  (various other sweep scripts from iteration)

tests/
  test_config.py     # Config YAML loading
  test_data.py       # All domain loaders + tokenization (parametrized)
  test_sae_analysis.py  # Contrastive classification with synthetic data
  test_lr_modulation.py # Feature importance + dimension importance
  test_trainers.py   # All 5 trainers verified with GPT-2
```

### Key Dependencies

- `sae-lens`: Loading pre-trained SAEs from Gemma Scope
- `transformers`: Gemma 2 2B model
- `peft`: LoRA implementation
- `modal`: Serverless GPU compute
- Model: `google/gemma-2-2b` (gated, needs HF token + license acceptance)
- SAE: `gemma-scope-2b-pt-res-canonical`, layer 20, 16K features

## Common Pitfalls

1. **Don't use `modal deploy` with `.spawn()` for fire-and-forget** — spawned functions die when the app exits. Use `modal run` with `.remote()` (blocks until done).

2. **The workspace path has a trailing space** (`/Users/aayush/coding/Neuroplasticity /`) — quote all paths.

3. **HF token must be in `.env` as `HUGGINGFACE_TOKEN`** — `__init__.py` normalizes it to `HF_TOKEN` and calls `huggingface_hub.login()`.

4. **Gemma 2 is gated** — user must accept license at https://huggingface.co/google/gemma-2-2b.

5. **LR sweeps should use 1K samples**, not full dataset. Scale peak LR by `1/√(data_ratio)` for larger datasets.

6. **EWC penalty must be measured after training**, not at initialization (where θ = θ* so penalty = 0).

7. **All trainers must go through `BaseTrainer`** to get consistent cosine scheduling, warmup, gradient clipping.

## What's Left To Do

1. Lock SGN config from grid sweep results
2. Lock EWC lambda from calibration sweep
3. Run definitive experiment ONCE: 4 methods × 9 domains × 7K samples
4. Run Track 2 ONCE with locked configs
5. Generate final figures
6. Report dev results separately from test results (to avoid benchmark maxing)
