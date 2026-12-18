from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file

from .clrf import CLRF
from .lora import add_lora_to_dinov3
from .pace import PACE


class DINOv3LoRAPACECLRF(nn.Module):
    """DINOv3 detector equipped with LoRA, PACE, and CLRF."""

    def __init__(
        self,
        backbone_name: str,
        backbone_checkpoint: str | Path,
        num_classes: int = 2,
        lora_rank: int = 2,
        lora_alpha: int = 2,
        clrf_hidden_dim: int = 256,
        clrf_retain_ratio: float = 0.70,
        use_pace: bool = True,
        pace_strength: float = 0.50,
        global_weight: float = 0.60,
    ) -> None:
        super().__init__()
        if not 0.0 <= global_weight <= 1.0:
            raise ValueError("global_weight must be in [0, 1]")
        self.global_weight = global_weight
        self.region_weight = 1.0 - global_weight
        self.use_pace = use_pace

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
        )
        checkpoint_path = Path(backbone_checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Backbone checkpoint does not exist: {checkpoint_path}"
            )

        backbone_state = load_file(str(checkpoint_path), device="cpu")
        self.backbone.load_state_dict(backbone_state, strict=True)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self.lora_layer_count = add_lora_to_dinov3(
            self.backbone,
            rank=lora_rank,
            alpha=lora_alpha,
        )

        embed_dim = int(getattr(self.backbone, "num_features", 1024))
        self.cls_head = nn.Linear(embed_dim, num_classes)
        self.clrf = CLRF(
            dim=embed_dim,
            num_classes=num_classes,
            hidden_dim=clrf_hidden_dim,
            retain_ratio=clrf_retain_ratio,
        )
        self.pace = PACE(
            embed_dim=embed_dim,
            strength=pace_strength,
        )

        self.backbone_checkpoint = str(checkpoint_path)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(images)

        if isinstance(tokens, dict):
            if "x_norm_clstoken" in tokens and "x_norm_patchtokens" in tokens:
                cls_token = tokens["x_norm_clstoken"]
                patch_tokens = tokens["x_norm_patchtokens"]
            else:
                raise KeyError(
                    "Unsupported dictionary output from backbone.forward_features"
                )
        else:
            cls_token = tokens[:, 0]
            patch_tokens = tokens[:, 1:]

        if self.training and self.use_pace:
            patch_tokens = self.pace(patch_tokens)

        global_logits = self.cls_head(cls_token)
        regional_logits = self.clrf(patch_tokens)
        return self.global_weight * global_logits + self.region_weight * regional_logits
