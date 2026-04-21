"""Tests for data loading pipeline.

Run with: uv run python -m pytest tests/test_data.py -v
"""

import pytest

from sgn.data import (
    DOMAIN_LOADERS,
    DomainData,
    TextDataset,
    load_domain,
    load_reference_texts,
    make_dataloader,
    tokenize_texts,
)

N_TRAIN = 8
N_EVAL = 2
N_REF = 5


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return tok


class TestDomainLoaders:
    """Each domain loader should return non-empty train and eval splits."""

    @pytest.mark.parametrize("domain_name", list(DOMAIN_LOADERS.keys()))
    def test_loader_returns_data(self, domain_name: str):
        loader = DOMAIN_LOADERS[domain_name]
        splits = loader(n_train=N_TRAIN, n_eval=N_EVAL)
        assert "train" in splits
        assert "eval" in splits
        assert len(splits["train"]) == N_TRAIN
        assert len(splits["eval"]) == N_EVAL
        assert all(isinstance(t, str) and len(t) > 10 for t in splits["train"])


class TestReferenceData:
    def test_load_reference(self):
        texts = load_reference_texts(n=N_REF)
        assert len(texts) == N_REF
        assert all(len(t) > 100 for t in texts)


class TestLoadDomain:
    def test_load_domain_returns_domain_data(self):
        data = load_domain("math", n_train=N_TRAIN, n_eval=N_EVAL, n_ref=N_REF)
        assert isinstance(data, DomainData)
        assert len(data.train_texts) == N_TRAIN
        assert len(data.eval_texts) == N_EVAL
        assert len(data.reference_texts) == N_REF


class TestTokenization:
    def test_tokenize_texts(self, gpt2_tokenizer):
        texts = ["Hello world, this is a test.", "Another test sentence here."]
        dataset = tokenize_texts(texts, gpt2_tokenizer, max_length=32)
        assert isinstance(dataset, TextDataset)
        assert len(dataset) == 2
        item = dataset[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item
        assert item["input_ids"].shape[0] == 32

    def test_make_dataloader(self, gpt2_tokenizer):
        texts = [f"Sample text number {i}" for i in range(8)]
        dl = make_dataloader(texts, gpt2_tokenizer, max_length=32, batch_size=4)
        batch = next(iter(dl))
        assert batch["input_ids"].shape == (4, 32)
        assert batch["labels"].shape == (4, 32)

    def test_labels_mask_padding(self, gpt2_tokenizer):
        texts = ["Short."]
        dataset = tokenize_texts(texts, gpt2_tokenizer, max_length=64)
        item = dataset[0]
        padding_mask = item["attention_mask"] == 0
        labels_masked = item["labels"] == -100
        assert (padding_mask == labels_masked).all()
