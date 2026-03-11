# SAE-Guided Neuroplasticity (SGN)

**Concept-level plasticity control for sequential post-training without cumulative degradation.**

SGN uses Sparse Autoencoder (SAE) feature decompositions to build concept-level plasticity maps that persist across a multi-stage post-training pipeline. Before each stage, contrastive activation analysis classifies SAE features as *plastic* (should adapt), *crystallized* (should be protected), or *shared* (moderate plasticity). These classifications are translated into per-weight learning rate masks, giving each stage awareness of what every previous stage modified.

This is standard fine-tuning with a smarter learning rate schedule derived from interpretability tools.

## Core Hypothesis

> Concept-level plasticity control compounds in advantage across multiple post-training stages, enabling both more aggressive individual stages and more stages total.

A method retaining 95% per stage yields 77% after 5 stages. One retaining 98% yields 90%. That 3% per-stage gap becomes 13% across a full pipeline. SGN targets this compounding effect.

## Method Overview

```
For each post-training stage:
  1. Contrastive Feature Classification
     - Run stage data + reference data through model
     - Collect activations → decompose via pre-trained SAE
     - Score each SAE feature: stage-specific vs. general
     - Classify: plastic / crystallized / shared

  2. Learning Rate Modulation
     - Map SAE feature classifications → per-weight LR multipliers
     - Using SAE decoder directions + weight alignment scores
     - Produce static LR mask (no per-step overhead)

  3. Fine-tune with masked learning rates

  4. Update persistent plasticity map
     - Newly-learned features → crystallized for next stage
```

## Architecture

```
src/sgn/
├── config.py           # Experiment configuration (model, SAE, stages, hyperparams)
├── data.py             # Dataset loading for each post-training domain
├── sae_analysis.py     # Contrastive SAE feature classification
├── plasticity_map.py   # Persistent plasticity map across pipeline stages
├── lr_modulation.py    # Feature → weight learning rate mask construction
├── trainer.py          # Fine-tuning with per-weight LR masks
├── evaluate.py         # Cross-stage evaluation harness
└── visualize.py        # Retention curves, heatmaps, feature visualizations

scripts/
├── run_pipeline.py     # Full pipeline orchestration (runs on Modal)
├── run_single_stage.py # Run one stage locally or on Modal (debugging)
└── run_baselines.py    # Vanilla FT, LoRA, EWC baselines
```

## Experimental Setup

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Model** | Gemma 2 2B | Small enough for fast iteration, has Gemma Scope SAEs |
| **SAEs** | Gemma Scope (`google/gemma-scope-2b-pt-res`) | Official Google SAEs, freely available, multiple layers |
| **SAE Library** | SAE Lens | Standard library for loading/using pre-trained SAEs |
| **Compute** | Modal Labs (A100) | Serverless GPU, pay-per-second |
| **Stages** | 6 sequential post-training domains | Designed to be distant (maximizes forgetting signal) |

### Post-Training Domains (6 stages)

1. **Medical Q&A** — MedQA subset
2. **Legal Reasoning** — LegalBench subset
3. **Code Generation** — CodeAlpaca
4. **Creative Writing** — WritingPrompts
5. **Mathematical Reasoning** — GSM8K / MATH
6. **Safety Alignment** — BeaverTails safe subset

### Baselines

| Method | Description |
|--------|-------------|
| Vanilla FT | Standard AdamW, uniform LR |
| LoRA | Low-rank adaptation via `peft` |
| EWC | Elastic Weight Consolidation (Fisher-based) |
| KL Penalty | KL divergence against reference model |
| **SGN (ours)** | SAE feature-guided per-weight LR masks |

### Compute Budget

- ~90 runs (5 methods × 6 stages × 3 seeds)
- Estimated 40–80 A100-hours
- ~$80–$300 on Modal

## Key Visualizations (Targets)

1. **Retention Curves** — Avg accuracy across all prior domains vs. number of stages (the main result)
2. **Domain Retention Heatmap** — Domains × checkpoints, color = accuracy
3. **Per-Domain Panels** — How each domain's accuracy evolves as later stages are added
4. **Feature Classification Validation** — Top SAE features per category with automated labels
5. **Plasticity Map Evolution** — How the crystallized set grows across stages

## Relationship to Prior Work

| Relationship | Method | How SGN Differs |
|-------------|--------|-----------------|
| **Direct ancestor** | [CRISP](https://github.com/tomerashuach/CRISP) (Ashuach et al., 2025) | Same contrastive SAE pipeline, but inverted: CRISP suppresses features (unlearning), SGN protects/boosts them (learning) |
| **Conceptual ancestor** | [EWC](https://github.com/kuc2477/pytorch-ewc) (Kirkpatrick et al., 2017) | Same idea (selective plasticity), but at concept level instead of weight level |
| **Nearest neighbor** | SAILS (2026) | SAILS uses SAE features for LoRA subspace init (single stage); SGN uses them for persistent LR masks (full pipeline) |
| **SAE infrastructure** | [Gemma Scope](https://huggingface.co/google/gemma-scope-2b-pt-res) / [SAE Lens](https://github.com/jbloomAus/SAELens) | We use these as-is for SAE loading and activation decomposition |

## Build Stages

| Phase | Milestone | Validation |
|-------|-----------|------------|
| 0 | Project scaffold, uv, Modal skeleton | `uv run python -c "import sgn"` + Modal deploys |
| 1 | Data loading for 6 domains | Inspect samples from each domain |
| 2 | Contrastive SAE feature classification | Run on 1 domain, inspect classified features |
| 3 | LR mask generation from features | Visualize mask values per layer |
| 4 | SGN trainer (single stage) | Train 1 domain, verify LR masking |
| 5 | Full 6-stage pipeline (SGN only) | End-to-end retention matrix |
| 6 | Baselines through same pipeline | Vanilla, LoRA, EWC results |
| 7 | Evaluation + visualization | All target figures |

## References

- Ashuach, T., et al. (2025). [CRISP: Persistent Concept Unlearning via Sparse Autoencoders](https://arxiv.org/abs/2508.13650). arXiv.
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS.
- Templeton, A., et al. (2024). Scaling Monosemanticity. Anthropic.
- SAILS (2026). Interpretable Safety Alignment via SAE-Constructed Low-Rank Subspace Adaptation. ICLR.
- Gao, L., et al. (2024). Scaling and Evaluating Sparse Autoencoders. OpenAI.
- Dohare, S., et al. (2024). Loss of plasticity in deep continual learning. Nature.

### Reference Implementations

- **CRISP repo** (contrastive SAE feature selection): https://github.com/tomerashuach/CRISP
- **SAE Lens** (loading/using pre-trained SAEs): https://github.com/jbloomAus/SAELens
- **Gemma Scope SAEs** (pre-trained SAE weights): https://huggingface.co/google/gemma-scope-2b-pt-res
- **Gemma Scope tutorial Colab**: https://colab.research.google.com/drive/17dQFYUYnuKnP6OwQPH9v_GSYUW5aj-Rp
- **Gemma Scope 2 tutorial Colab**: https://colab.research.google.com/drive/1NhWjg7n0nhfW--CjtsOdw5A5J_-Bzn4r
- **EWC PyTorch** (baseline reference): https://github.com/kuc2477/pytorch-ewc
- **Modal fine-tuning examples**: https://modal.com/docs/examples/unsloth_finetune

## Setup

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create venv and install
uv sync

# Configure Modal
modal token set --token-id <id> --token-secret <secret> --profile=autosana
modal profile activate autosana

# Run a single stage (debugging)
uv run python scripts/run_single_stage.py --stage medical --method sgn

# Run full pipeline on Modal
uv run modal run scripts/run_pipeline.py
```
