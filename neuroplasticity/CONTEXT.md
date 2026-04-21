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

**`evaluate_perplexity` had a padding-token bug that invalidated all results.** The evaluation passed `labels=inputs["input_ids"]` without masking padding to `-100`. Training correctly masked padding. After fine-tuning, the model became more confident about continuing domain text (higher P(continuation), lower P(EOS)). Since `pad_token = eos_token`, every padding position in eval was penalized for this — the better the model learned, the *worse* the measured PPL got. This produced the false "Catch-22" where no LR seemed to work: higher LR = more learning = more confident continuations = lower P(EOS) = higher padding loss in eval. **Fix**: `labels = input_ids.clone(); labels[attention_mask == 0] = -100` and token count from `(labels[:, 1:] != -100).sum()`.

**Gradient masking doesn't work with Adam.** Our first implementation scaled gradients by the mask before the optimizer step. SGN performed identically to vanilla. The fix (masking the weight update, not the gradient) produced a 3.5x improvement immediately.

**LR mask building must be lazy.** Materializing 2.6B-element tensors per parameter took 5+ minutes and caused Modal heartbeat timeouts. The compact `LRMask` representation (2304 floats + per-layer scalars) builds instantly and computes per-parameter masks on-the-fly during training.

**EWC bugs found and fixed:** (1) Fisher was reset each stage instead of accumulated — now uses Online EWC. (2) Per-element normalization made the penalty ~1e-17, effectively zero — now uses raw sum like the original paper. (3) Fisher/anchors stored in float32 on CPU to prevent OOM, moved to GPU at start of each training stage.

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

### Methods Compared

All configs locked from fair sweep (`sweep_fair_parallel.py`):

| Method | Implementation | Key Params |
|--------|---------------|-----------|
| **SGN** | Per-weight update masking from SAE feature classification | lr=2e-5, p90/c10, 20:1 ratio (cryst=0.05, shared=0.3) |
| **Vanilla** | Standard AdamW fine-tuning | lr=2e-5 |
| **EWC** | Online EWC with accumulated Fisher, raw sum penalty | lr=2e-5, λ=1e7 |
| **LoRA** | peft LoRA with auto-detected target modules | lr=5e-5, rank=32 |

## Accessing Results

### Where Results Live

**Modal Volume** (`sgn-outputs`): All experiment results are saved here by the remote GPU functions. Files persist across runs.

```bash
# List all result files on Modal volume
uv run modal volume ls sgn-outputs

# Download a specific file
uv run modal volume get sgn-outputs <filename> outputs/<filename>

# Download all results + generate figures in one command
uv run python scripts/make_figures.py
```

**Local `outputs/` directory**: Downloaded results and generated figures. This directory is in `.gitignore` (except `outputs/figures/` and `outputs/summary.txt` which are committed).

### Result File Types

**Track 1 (per-method, saved by each GPU independently):**
- `result_vanilla.json`, `result_sgn.json`, `result_ewc.json`, `result_lora.json` — full per-stage retention data
- `results.json` — combined results from all methods (created by `collect_results` function)
- `summary.txt` — human-readable comparison table
- `comparison.csv` — cross-method comparison
- `retention_{method}.csv` — retention matrix per method
- `plasticity_map_sgn.json` — SGN's accumulated feature classifications

**Track 2 (per-method):**
- `track2_vanilla.json`, `track2_sgn.json`, `track2_ewc.json`, `track2_lora.json`
- Each contains: baseline scores, per-stage scores (safety_refusal_rate, benign_refusal_rate, instruct_ppl, code_ppl, ref_ppl)

**Sweep results (from hyperparameter tuning):**
- `sweep_7k_vanilla.json`, `sweep_7k_sgn.json`, `sweep_7k_lora.json` — LR sweep at 7K samples
- `sweep_sgn_grid.json` — joint LR × ratio grid for SGN
- `sweep_sgn_thresholds.json` — SGN percentile/ratio sweep at 1K, 2-stage
- `sweep_ewc_1k.json` — EWC lambda calibration

### Reading Result Files

```python
import json

# Track 1: per-method results
with open('outputs/result_sgn.json') as f:
    data = json.load(f)
    print(data['avg_retention'])     # list of avg PPL per stage
    print(data['ref_ppls'])          # reference PPL per stage
    print(data['stage_results'])     # detailed per-stage data
    print(data['baseline_ppls'])     # pre-training PPL per domain

# Track 2: safety-helpfulness tradeoff
with open('outputs/track2_sgn.json') as f:
    data = json.load(f)
    print(data['baseline'])          # pre-training metrics
    print(data['stage_scores'])      # list of dicts with safety_refusal_rate, etc.
    print(data['stage_names'])       # ['instruct', 'code', 'safety_refusal']

# Sweep results
with open('outputs/sweep_sgn_grid.json') as f:
    data = json.load(f)
    print(data['baseline'])          # baseline PPLs
    print(data['vanilla'])           # vanilla baseline results
    for r in data['sgn_grid']:       # each SGN config
        print(r['label'], r['retention'], r['med_s2'], r['ref_s2'])
```

### Generating Figures

```bash
# Download all results from Modal + generate 7 figure types
uv run python scripts/make_figures.py

# Skip download, use local files
uv run python scripts/make_figures.py --skip-download

# Figures saved to outputs/figures/:
#   fig1_retention_curves.png    — Track 1 main result (avg PPL vs stages)
#   fig2_reference_trajectory.png — general knowledge over stages
#   fig3_domain_heatmaps.png     — side-by-side heatmaps per method
#   fig4_per_domain_panels.png   — how each domain degrades over stages
#   fig5_plasticity_map.png      — SGN crystallized feature growth
#   fig6_safety_helpfulness.png  — Track 2 scatter (safety vs helpfulness)
#   fig7_track2_evolution.png    — Track 2 metrics across 3 stages
```

### Running Experiments

```bash
# Full Track 1 experiment (4 methods × 9 domains, parallel GPUs)
uv run modal run scripts/run_experiment.py --n-train 7000 --epochs 1

# Full Track 2 experiment (4 methods × 3 stages, parallel GPUs)
uv run modal run scripts/run_track2.py --n-train 7000

# These require laptop to stay open (modal run blocks until done).
# Each method runs on its own A100-80GB GPU.
# Results saved to Modal volume 'sgn-outputs' as each method completes.
```

### Monitoring Running Experiments

Results appear on the Modal volume as each method's GPU finishes:

```bash
# Check what's been saved so far
uv run modal volume ls sgn-outputs

# Download a result as soon as it appears
uv run modal volume get sgn-outputs track2_sgn.json outputs/track2_sgn.json
```

The local terminal output from `modal run` is often buffered/delayed — check the volume for the most up-to-date results.

## Hyperparameter Tuning History

### The Evaluation Bug and Re-Sweep

**All results before the eval fix are unreliable.** The old `evaluate_perplexity` included padding tokens (EOS) in the loss. This made it look like training degraded performance even when the model was clearly learning (training loss ~2.5 nats while eval reported PPL = 944). The apparent "LR sensitivity" was actually the eval rewarding models that didn't change (P(EOS) stayed the same) and punishing models that learned (P(EOS) dropped as the model preferred continuing domain text over stopping).

**Previous LR conclusions were wrong.** The "optimal" LRs (1e-7 for SGN, 5e-8 for vanilla) were in the regime where models barely changed — they "won" the old eval by doing almost nothing. With fixed eval, proper fine-tuning LRs (1e-5 to 5e-5 for full FT, 1e-4 to 3e-4 for LoRA) should show the real picture: models learn their domain, and the question is who retains prior domains better.

**Re-sweep in progress**: `sweep_all_fixed.py` tests all 4 methods across proper LR ranges with the corrected evaluation. Results will replace all previous tuning.

### SGN Ratio Tuning

Swept LR × ratio jointly on 1K samples, 2-stage (medical → legal). The ratio controls how much crystallized vs shared features update relative to plastic:

| Ratio (P:C) | Meaning | Best for |
|-------------|---------|----------|
| 5:1 | Gentle — crystallized still updates at 20% | Track 2 (needs adaptability) |
| 10:1 | Moderate | Good balance |
| 20:1 | Aggressive protection | Track 1 (pure retention) |
| 50:1 | Near-freeze crystallized | Over-protective |

Winner: **5:1 ratio at LR=1e-7** — best absolute PPLs across all domains AND good retention.

### EWC Lambda Calibration

EWC's quadratic penalty must be calibrated empirically:
1. Train S1, compute Fisher
2. Train S2 with lambda=1, measure raw penalty
3. Set lambda so penalty ≈ 25% of CE loss

At LR=1e-7 with raw sum (no normalization): raw penalty ≈ 1.87e-9, target lambda ≈ 5e8.
Fisher and anchor params are stored in float32 on CPU (saves 20GB VRAM), moved to GPU at training start.

### Sweep Scripts

| Script | What it tests | Time |
|--------|-------------|------|
| `sweep_all_fixed.py` | All 4 methods, proper LR range, corrected eval | ~80 min, 1 GPU |
| `sweep_fair_parallel.py` | EWC λ, SGN ratio, LoRA rank at lr=2e-5 (parallel) | ~35 min, 3 GPUs |
| `sweep_sgn_grid.py` | LR × ratio (18 configs) at 1K, 2-stage | ~40 min, 1 GPU |
| `sweep_sgn_thresholds.py` | Percentiles + multipliers (12 configs) at 1K, 2-stage | ~48 min, 1 GPU |
| `sweep_all_7k_deploy.py` | All 4 methods at 7K (validation) | ~35 min, 4 GPUs |

## Current State (what's running / what's done)

### Critical: Evaluation Bug Fixed
- `evaluate_perplexity` now correctly masks padding tokens in labels (matching training)
- **All previous PPL measurements are invalid** — they were inflated by padding token loss
- Previous "definitive runs" at LR=1e-7 were stopped because the buggy eval made it impossible to distinguish learning from degradation

### Re-Sweep In Progress
- `sweep_all_fixed.py` running on 1 A100-80GB
- Tests: Vanilla, SGN, EWC × 5 LRs (5e-7 to 2e-5) + LoRA × 5 LRs (1e-5 to 1e-3)
- 1K samples, 2 stages (medical → legal), 1 epoch
- This will establish the correct LR for each method before launching definitive runs

### Next Steps After Sweep
1. Lock optimal LR per method from sweep results
2. Re-run definitive Track 1 (4 methods × 9 domains × 1K samples)
3. Re-run definitive Track 2 (4 methods × 3 stages × 1K samples)
4. Final validation at 7K if 1K results are promising

## Infrastructure

### Modal Labs (GPU Compute)

- All experiments run on Modal A100-80GB GPUs
- Model weights cached in `sgn-model-cache` volume (persists, saves download time)
- Results saved to `sgn-outputs` volume (persists across runs)
- Scripts use `modal run` (need local connection alive)
- Each method runs on its own GPU in parallel via `.spawn()` + `.get()`

### Key Dependencies

- `sae-lens`: Loading pre-trained SAEs from Gemma Scope
- `transformers`: Gemma 2 2B model
- `peft`: LoRA implementation
- `modal`: Serverless GPU compute
- Model: `google/gemma-2-2b` (gated, needs HF token + license acceptance)
- SAE: `gemma-scope-2b-pt-res-canonical`, layer 20, 16K features

## Common Pitfalls

1. **Don't use `modal deploy` with `.spawn()` for fire-and-forget** — spawned functions die when the app exits. Use `modal run` with `.spawn()` + `.get()` (blocks until done).

2. **The workspace path has a trailing space** (`/Users/aayush/coding/Neuroplasticity /`) — quote all paths.

3. **HF token must be in `.env` as `HUGGINGFACE_TOKEN`** — `__init__.py` normalizes it to `HF_TOKEN` and calls `huggingface_hub.login()`.

4. **Gemma 2 is gated** — user must accept license at https://huggingface.co/google/gemma-2-2b.

5. **LR sweeps should use 1K samples**, not full dataset. The 1K optimal LR applies at 7K because cosine scheduling adjusts the decay curve length.

6. **EWC Fisher must be computed in float32** and stored on CPU between stages. Move to GPU once at training start, not per-step.

7. **All trainers must go through `BaseTrainer`** to get consistent cosine scheduling, warmup, gradient clipping.

8. **Modal terminal output is buffered** — check `uv run modal volume ls sgn-outputs` for actual completion status rather than watching terminal output.

## File Map

```
Neuroplasticity/
├── CONTEXT.md                  ← You are here
├── README.md                   ← Project overview + method description
├── pyproject.toml              ← uv project config + dependencies
├── configs/
│   └── gemma2b_6stage.yaml     ← Default experiment config
├── src/sgn/                    ← Core library
│   ├── __init__.py             ← .env loading, HF token
│   ├── config.py               ← Dataclass configs (locked HPs from fair sweep)
│   ├── data.py                 ← 11 domain loaders + tokenization
│   ├── sae_analysis.py         ← Contrastive feature classification (single + multi-layer)
│   ├── plasticity_map.py       ← Persistent crystallized feature set
│   ├── lr_modulation.py        ← LRMask construction (single + multi-layer SAE support)
│   ├── trainer.py              ← BaseTrainer + SGN, Vanilla, EWC, LoRA, KL trainers
│   ├── evaluate.py             ← Perplexity (padding-fixed) + Track 2 metrics
│   ├── results.py              ← JSON/CSV/TXT serialization
│   └── visualize.py            ← Publication figures
├── scripts/                    ← All scripts run on Modal GPUs
│   ├── run_definitive.py       ← ** Main: Track 1 + Track 2, 8 GPUs, detachable **
│   ├── run_experiment.py       ← Track 1 only: 4 methods × N domains
│   ├── run_track2.py           ← Track 2 only: 4 methods × 3 conflicting stages
│   ├── run_multilayer_and_9b.py ← Scaling: multi-layer SAE (2B) + 9B model comparison
│   ├── sweep_all_fixed.py      ← Post-fix LR sweep: all 4 methods (canonical)
│   ├── sweep_fair_parallel.py  ← Fair HP sweep: EWC λ, SGN ratio, LoRA rank (parallel)
│   ├── sweep_sgn_grid.py       ← SGN LR × ratio grid (18 configs)
│   ├── sweep_sgn_thresholds.py ← SGN percentile calibration
│   ├── sweep_all_7k_deploy.py  ← 7K validation sweep
│   ├── make_figures.py         ← Download results + generate figures
│   ├── sanity_check.py         ← Quick 1-stage diagnostic
│   ├── test_single_stage.py    ← End-to-end integration test
│   └── test_sae_pipeline.py    ← SAE analysis pipeline test
├── tests/                      ← Unit tests
│   ├── test_config.py
│   ├── test_data.py
│   ├── test_sae_analysis.py
│   ├── test_lr_modulation.py
│   └── test_trainers.py
├── outputs/
│   ├── definitive/             ← Latest experiment results (from Modal volume)
│   ├── figures/                ← Generated PNGs
│   └── *.json                  ← Sweep results
├── .env                        ← HUGGINGFACE_TOKEN (gitignored)
└── modal_setup.txt             ← Modal token setup (gitignored)
```
