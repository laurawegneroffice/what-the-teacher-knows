"""Our ONLY deviation from Edin's vendored decoders (src/edin_attention.py).

Edin's LabelAttention ignores its `attention_masks` argument entirely, and his
LabelCrossAttention masks padded tokens with an additive `float("-inf")`. Under bf16 a
fully-padded query row of -inf softmaxes to NaN (the commented-out NaN workaround in the
vendored file is evidence they hit exactly this). We therefore subclass both and override
`forward` to mask with a large *finite* negative value, in fp32, via one shared helper.

Nothing else changes: weights, shapes, and the unmasked computation are identical to the
parent classes.
"""

from typing import Callable, Optional

import torch

from edin_attention import LabelAttention, LabelCrossAttention


def masked_softmax_fp32(
    scores: torch.Tensor,
    pad_mask: Optional[torch.Tensor],
    dim: int,
) -> torch.Tensor:
    """Softmax over `dim`, masking padded positions with a finite fp32 sentinel.

    Cast logits to fp32, masked_fill padded positions (pad_mask True) with
    torch.finfo(torch.float32).min, softmax in fp32, cast the attention weights back to
    the input dtype. Finite (never -inf), so a fully-padded row yields a uniform-ish row
    rather than NaN. Same helper for both subclasses; `pad_mask` broadcasts against
    `scores`.
    """
    value_dtype = scores.dtype
    s = scores.float()
    if pad_mask is not None:
        s = s.masked_fill(pad_mask, torch.finfo(torch.float32).min)
    attn = torch.softmax(s, dim=dim)
    return attn.to(value_dtype)


class MaskedLabelAttention(LabelAttention):
    """LabelAttention that honours the padding mask before the per-code token softmax."""

    def forward(
        self,
        x: torch.Tensor,
        attention_masks: Optional[torch.Tensor] = None,
        output_attention: bool = False,
        attn_grad_hook_fn: Optional[Callable] = None,
    ) -> torch.Tensor:
        weights = torch.tanh(self.first_linear(x))          # [B, L, proj]
        att_weights = self.second_linear(weights)           # [B, L, C]
        pad_mask = None
        if attention_masks is not None:
            pad_mask = (attention_masks == 0).unsqueeze(-1)  # [B, L, 1] True where padded
        att_weights = masked_softmax_fp32(att_weights, pad_mask, dim=1).transpose(1, 2)
        weighted_output = att_weights @ x                   # [B, C, input]
        output = (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        )
        if output_attention:
            return output, att_weights
        return output


class MaskedLabelCrossAttention(LabelCrossAttention):
    """LabelCrossAttention with the -inf mask replaced by the shared finite fp32 mask."""

    def forward(
        self,
        x: torch.Tensor,
        attention_masks: Optional[torch.Tensor] = None,
        output_attention: bool = False,
        attn_grad_hook_fn: Optional[Callable] = None,
    ) -> torch.Tensor:
        V = self.weights_v(x)
        K = self.weights_k(x)
        Q = self.label_representations
        att_weights = Q.matmul(K.transpose(1, 2))           # [B, C, L]
        pad_mask = None
        if attention_masks is not None:
            # pad the mask up to x's seq length, exactly as the vendored class does
            am = torch.nn.functional.pad(
                attention_masks, (0, x.size(1) - attention_masks.size(1)), value=0
            )
            pad_mask = (am == 0).unsqueeze(1)               # [B, 1, L] True where padded
        attention = masked_softmax_fp32(att_weights / self.scale, pad_mask, dim=2)
        if attn_grad_hook_fn is not None:
            attention.register_hook(attn_grad_hook_fn)
        y = attention @ V                                   # [B, C, input]
        y = self.layernorm(y)
        output = (
            self.output_linear.weight.mul(y)
            .sum(dim=2)
            .add(self.output_linear.bias)
        )
        if output_attention:
            return output, att_weights
        return output
