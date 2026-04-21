# LoRA Fact Learning: Continual Memory via Weight Updates

## What This Is

An experiment comparing **weight-based memory** (O-LoRA continual fine-tuning) against **retrieval-based memory** (Mem0-style extract+embed+retrieve) for teaching a personal assistant persistent facts across 100 sessions.

The core question: can we teach an LLM new facts by fine-tuning LoRA adapters, and have it retain and *apply* those facts proactively — without needing them in context?

## Architecture

```
100 Sessions (placeholder or WildChat conversations)
    │
    ├── Each session has:
    │   ├── Real conversations (organic noise)
    │   ├── Injected identity/update exchanges (fact establishment)
    │   ├── Memory test prompts (recall evaluation)
    │   └── Applied memory tests (Orin Labs style — can it USE facts in novel tasks?)
    │
    ├── Method A: O-LoRA (weight-based)
    │   ├── Extract facts → generate training phrasings → LoRA fine-tune
    │   ├── Orthogonal constraint prevents catastrophic forgetting
    │   ├── Merge adapter after each session → accumulate knowledge in weights
    │   └── Model: Qwen/Qwen3.5-35B-A3B (MoE, 3B active params)
    │
    └── Method B: Retrieval baseline (context-based)
        ├── Extract facts via LLM → embed with text-embedding-3-small
        ├── Store embeddings in-memory with cosine similarity search
        ├── At eval: retrieve top-10 memories → inject into system prompt
        └── Model: GPT-5.4 (OpenAI API)
```

## Key Files

| File | Purpose |
|------|---------|
| `run_continual_facts.py` | **Main orchestration script.** Contains everything: session building, O-LoRA training, retrieval baseline, evaluation, and Modal entrypoints. ~2660 lines. |
| `build_sessions.py` | **Older session builder** (separate persona — "Aayush at Autosana"). Not used by the main pipeline; `run_continual_facts.py` has its own `build_sessions()` with the "Alex Chen at Meridian Health" persona. |
| `run_fact_learning.py` | **Original single-shot fact learning script.** Deprecated in favor of `run_continual_facts.py`. Useful as a simpler reference. |

## The Persona & Fact Registry

The experiment simulates a software engineer ("Alex Chen", Senior Backend Engineer at Meridian Health) who uses an AI assistant across 100 sessions. Facts are introduced naturally through conversations and evolve over time:

- **68 facts** across categories: identity, tech stack, preferences, team, projects, workflows, company
- **13 temporal updates**: e.g., PostgreSQL → CockroachDB (session 20), GitHub Actions → Buildkite (session 50), Sarah leaves → Mia joins (session 55-56)
- **~200 recall tests**: "What's my primary language?" "Who is the frontend lead?"
- **16 applied tests** (Orin Labs style): Scenario tasks where facts should *implicitly* influence output. E.g., "Design an endpoint for sharing patient lab results" should proactively mention HIPAA compliance without being asked.

## Running

### Prerequisites

- Modal account with GPU access (A100-80GB for O-LoRA)
- Modal secrets: `huggingface-secret` (HF_TOKEN), `openai-secret` (OPENAI_API_KEY)
- Run from the `neuroplasticity` subdirectory (has the working venv with modal):
  ```bash
  cd /Users/aayush/coding/continual_learning/neuroplasticity
  ```

### Commands

```bash
# Retrieval baseline (GPT-5.4, ~50 min, no GPU needed)
uv run modal run ../lora_fact_learning/run_continual_facts.py --mem0 --n-sessions 100 --eval-every 10

# O-LoRA training (Qwen 3.5 35B-A3B, ~3-4 hours on A100-80GB)
uv run modal run ../lora_fact_learning/run_continual_facts.py --n-sessions 100 --eval-every 10

# Preprocess WildChat sessions (optional, for real conversation data)
uv run modal run ../lora_fact_learning/run_continual_facts.py --preprocess --n-sessions 100

# Local test (no GPU, placeholder conversations)
python lora_fact_learning/run_continual_facts.py --n-sessions 10
```

### Modal Volumes

| Volume | Mount | Contents |
|--------|-------|----------|
| `calign-model-cache` | `/cache` | HuggingFace model weights |
| `calign-data` | `/data` | WildChat preprocessed data |
| `fact-learning-outputs` | `/outputs` | Results, traces, sessions |

Key files on `fact-learning-outputs`:
- `continual_facts/wildchat_sessions.json` — preprocessed sessions (shared by both methods)
- `continual_facts/mem0_final.json` — retrieval baseline results
- `continual_facts/mem0_traces.json` — full audit log of every add/search/eval
- `continual_facts/olora_progress.json` — O-LoRA checkpoints (written during training)
- `continual_facts/olora_wildchat_final.json` — O-LoRA final results

Download results: `uv run modal volume get fact-learning-outputs continual_facts/<file> ./<local_path>`

## Current Status (as of 2026-04-21)

### Retrieval Baseline: COMPLETE ✓

GPT-5.4 with transparent extract+embed+retrieve pipeline (replaced Mem0 library due to v2.0.0 persistence bug):

| Session | Facts | Recall | Applied | Token Recall |
|---------|-------|--------|---------|--------------|
| 10 | 30 | 33.3% | 50.0% | 75.4% |
| 20 | 49 | 40.0% | 44.3% | 78.1% |
| 50 | 57 | 45.3% | 45.3% | 76.5% |
| 70 | 64 | 50.8% | 42.0% | 79.4% |
| **100** | **68** | **51.9%** | **50.1%** | **83.0%** |

- 173 memories stored, 192K input + 96K output tokens
- Full traces saved to `mem0_traces.json` for auditability
- Strengths: No forgetting, good applied reasoning
- Weaknesses: Temporal updates (old facts persist alongside new ones — still recommends Sarah after she left)

### O-LoRA: IN PROGRESS 🔄

Currently running on Modal (A100-80GB). Qwen3.5-35B-A3B with rank-32 LoRA, orthogonal subspace constraint.

Early results (will be updated by the next session):
- Session 10: **55.6% recall** (vs baseline 33.3%) — strong early learning
- Session 20: **23.3% recall** (vs baseline 40.0%) — forgetting starting to appear
- Reference PPL stable at ~25

The run is executing at: https://modal.com/apps/autosana/main/ap-QToUY8x3YjY95VFjyMbHMg

To check progress:
```bash
# Check terminal output
tail -30 /Users/aayush/.cursor/projects/Users-aayush-coding-continual-learning-lora-fact-learning/terminals/492675.txt

# Download intermediate results
cd neuroplasticity && uv run modal volume get fact-learning-outputs continual_facts/olora_progress.json /tmp/olora_progress.json
```

## What Needs to Happen Next

### 1. Wait for O-LoRA to finish
The run should complete in ~2-3 more hours. Check for the final results file:
```bash
uv run modal volume ls fact-learning-outputs continual_facts/
# Look for olora_wildchat_final.json
```

### 2. Compare head-to-head
Download both result files and compare:
- Recall accuracy curves (O-LoRA vs retrieval)
- Applied test scores (the real differentiator)
- Token recall (partial credit metric)
- Reference PPL (knowledge degradation in O-LoRA)
- Temporal update handling (where O-LoRA might shine)

### 3. Known Issues to Fix

1. **O-LoRA doesn't evaluate applied tests** — `_evaluate_fact_recall` only handles recall prompts with `gold` values. Applied prompts (keyword-based) are collected but not evaluated. The retrieval baseline evaluates both. To make comparison fair, O-LoRA needs applied eval added (generate from the model, then check keywords — similar logic to the retrieval baseline's eval).

2. **Unsloth import fails** — Current `trl` version is incompatible (`ConstantLengthDataset` import error). Falls back to HF transformers, which is slower and uses more VRAM. Fix: pin `trl<1.0` or update the Unsloth integration.

3. **Padding side warning** — "right-padding was detected" during generation. Should set `tokenizer.padding_side = 'left'` before eval generation passes.

4. **Eval prompt format** — Recall eval prompts like "Do you remember my company description?" are phrased as questions, but the model is trained on declarative phrasings. Consider adding completion-style evals too (the `_build_completion_eval_prompts` function exists but isn't wired up).

### 4. Future Improvements

- **WildChat data**: Run `--preprocess` to use real conversations instead of placeholders
- **Increase LoRA rank**: Try rank 64 or 128 for more capacity
- **EWC comparison**: Add Elastic Weight Consolidation as a third method
- **Multi-GPU**: Use `modal.Function.spawn()` to run O-LoRA and retrieval in parallel
- **Hybrid approach**: Use O-LoRA for core facts + retrieval for long-tail knowledge

## Code Structure of `run_continual_facts.py`

```
Lines 1-65:      Modal app, images, volumes
Lines 66-72:     mem0_image definition (lightweight, no GPU)
Lines 73-1020:   Phase 1 — Fact registry, injection templates, memory tests,
                 applied tests, session builder (all pure Python, no ML deps)
Lines 1020-1070: WildChat loader + placeholder conversation generator
Lines 1070-1350: build_sessions() — core preprocessing function
Lines 1350-1400: Modal preprocessing wrapper
Lines 1400-1530: Phase 2 helpers — training text builder, eval functions
Lines 1530-1840: run_olora() — O-LoRA training loop with orthogonal constraint
Lines 1840-1860: _save_mem0_progress helper
Lines 1860-2250: run_mem0_baseline() — retrieval baseline with MemoryStore class
Lines 2250-2400: main() entrypoint with --preprocess, --mem0, default (olora)
Lines 2400-2660: Local test mode (no Modal needed)
```

## Environment

- **Modal secrets**: `huggingface-secret` (HF_TOKEN), `openai-secret` (OPENAI_API_KEY)
- **OpenAI key** is in `/Users/aayush/coding/continual_learning/.env`
- **Working venv**: Use `neuroplasticity/` subdirectory for `uv run modal ...` commands (the root `.venv` has a stale symlink)
- **Git**: Repo is at `/Users/aayush/coding/continual_learning`, workspace is the `lora_fact_learning/` subdirectory
