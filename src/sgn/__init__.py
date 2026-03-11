"""SAE-Guided Neuroplasticity (SGN).

Concept-level plasticity control for sequential post-training pipelines.
Uses Sparse Autoencoder feature decompositions to build persistent plasticity
maps that modulate per-weight learning rates across training stages.
"""

__version__ = "0.1.0"


def _load_env() -> None:
    """Load .env file if present and authenticate with HuggingFace."""
    import os
    from pathlib import Path

    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            os.environ[key] = value

    # Normalize HF token: datasets/transformers look for HF_TOKEN
    token = None
    for alias in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if alias in os.environ:
            token = os.environ[alias]
            break

    if token:
        os.environ["HF_TOKEN"] = token
        try:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)
        except Exception:
            pass


_load_env()
