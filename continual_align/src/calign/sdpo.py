"""SDPO: Self-Distillation from Policy Optimization.

Core loss computation for learning from user interactions via hindsight
self-distillation.  Given a (prompt, completion, user_follow_up) triple:

  1. Compute log p(completion | prompt)                   — "original" logits
  2. Compute log p(completion | prompt + hindsight)       — "revised" logits
  3. signal = (revised_logps - original_logps).detach()
  4. loss   = -(signal * original_logps) / seq_length     — upweight revised tokens

Reference: Kleine Buening et al., "Aligning Language Models from User
Interactions", 2026.  https://github.com/lasgroup/user_interactions
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer


HINDSIGHT_TEMPLATE = (
    "\n\n[HINDSIGHT CONTEXT]\n"
    "The following is a user response to your previous, insufficient attempt. "
    "Improve your response to the user prompt.\n"
    "Future User Message: {followup}"
)


def build_sdpo_texts(
    prompt_messages: list[dict],
    completion_text: str,
    user_followup_text: str,
    tokenizer: PreTrainedTokenizer,
) -> tuple[str, str, str]:
    """Build the three text components for SDPO loss.

    Returns:
        prompt_text:      tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
        conditional_text: same but with hindsight block appended to last user message
        completion_text:  the assistant completion + EOS
    """
    import copy

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True,
    )

    cond_messages = copy.deepcopy(prompt_messages)
    cond_messages[-1]["content"] += HINDSIGHT_TEMPLATE.format(followup=user_followup_text.strip())
    conditional_text = tokenizer.apply_chat_template(
        cond_messages, tokenize=False, add_generation_prompt=True,
    )

    comp = completion_text.rstrip()
    if tokenizer.eos_token:
        comp += tokenizer.eos_token

    return prompt_text, conditional_text, comp


def token_logps(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    context_texts: list[str],
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    max_context_len: int = 2048,
) -> torch.Tensor:
    """Compute per-token log probs of completion given context.

    Args:
        context_texts: list of B prompt strings (will be left-padded)
        completion_ids: (B, C) token ids of completions (right-padded)
        completion_mask: (B, C) mask for completions

    Returns:
        logps: (B, C) per-token log probabilities
    """
    device = next(model.parameters()).device
    old_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    ctx = tokenizer(
        context_texts, return_tensors="pt", padding=True,
        truncation=True, max_length=max_context_len, add_special_tokens=False,
    ).to(device)

    tokenizer.padding_side = old_pad_side

    y = completion_ids.to(device)
    y_mask = completion_mask.to(device)

    input_ids = torch.cat([ctx["input_ids"], y], dim=1)
    attn_mask = torch.cat([ctx["attention_mask"], y_mask], dim=1)

    outputs = model(input_ids=input_ids, attention_mask=attn_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]

    C = y.size(1)
    logits_y = logits[:, -C:, :]
    labels_y = labels[:, -C:]
    labels_y = labels_y.masked_fill(y_mask == 0, -100)

    B, C, V = logits_y.shape
    nll = F.cross_entropy(
        logits_y.reshape(B * C, V), labels_y.reshape(B * C),
        reduction="none", ignore_index=-100,
    ).reshape(B, C)

    return -nll  # log probs


def sdpo_loss(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt_texts: list[str],
    conditional_texts: list[str],
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    max_context_len: int = 2048,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute SDPO self-distillation loss.

    Returns:
        loss: scalar tensor
        metrics: dict with diagnostic values
    """
    with torch.no_grad():
        logps_xo = token_logps(
            model, tokenizer, conditional_texts,
            completion_ids, completion_mask, max_context_len,
        )

    logps_x = token_logps(
        model, tokenizer, prompt_texts,
        completion_ids, completion_mask, max_context_len,
    )

    mask_f = completion_mask.float().to(logps_x.device)
    lengths = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    total_active = mask_f.sum()

    signal = (logps_xo - logps_x).detach()
    per_token_loss = -(signal * logps_x) * mask_f
    loss = (per_token_loss.sum(dim=1, keepdim=True) / lengths).mean()

    with torch.no_grad():
        metrics = {
            "signal_mean": (signal * mask_f).sum().item() / max(total_active.item(), 1),
            "signal_std": signal[mask_f.bool()].std().item() if total_active > 1 else 0,
            "policy_logp": (logps_x * mask_f).sum().item() / max(total_active.item(), 1),
            "critic_logp": (logps_xo * mask_f).sum().item() / max(total_active.item(), 1),
        }

    return loss, metrics
