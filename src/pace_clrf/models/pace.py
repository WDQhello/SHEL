from __future__ import annotations

import torch
import torch.nn as nn


class PACE(nn.Module):
    """Patch-Adaptive Complementary Enhancement (Eqs. 3-6)."""

    def __init__(self, embed_dim: int, strength: float = 0.20) -> None:
        super().__init__()
        self.strength = strength
        self.style_fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )
        self.freq_mask = nn.Parameter(torch.randn(embed_dim // 2 + 1) * 0.01)
        self.noise_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.gate = nn.Linear(embed_dim, 3, bias=False)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # Eq. (3): nonlinear token transformation.
        style_features = self.style_fc(patch_tokens)

        # Eq. (4): modulate the embedding spectrum, shared across patches.
        x = patch_tokens
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        spectrum = torch.fft.rfft(x, dim=-1)
        frequency_features = torch.fft.irfft(
            spectrum * (1 + self.freq_mask), n=x.shape[-1], dim=-1
        ).to(patch_tokens.dtype)

        # Eqs. (5)-(6): evaluation sets the noise term to zero without
        # renormalizing the other two gate weights.
        weights = self.gate(patch_tokens).softmax(dim=-1)
        alpha, beta, gamma = weights.chunk(3, dim=-1)
        enhanced = alpha * style_features + beta * frequency_features
        if self.training:
            noise_features = self.noise_proj(torch.randn_like(patch_tokens))
            enhanced = enhanced + gamma * noise_features
        return patch_tokens + self.strength * enhanced
