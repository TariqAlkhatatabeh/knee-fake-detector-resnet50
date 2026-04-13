from __future__ import annotations

from pathlib import Path

import timm
import torch


def build_resnet50(pretrained: bool = True) -> torch.nn.Module:
    if pretrained:
        try:
            return timm.create_model("resnet50", pretrained=True, num_classes=1, in_chans=3)
        except Exception:
            pass
    return timm.create_model("resnet50", pretrained=False, num_classes=1, in_chans=3)


def try_load_safetensors_weights(model: torch.nn.Module, weight_path: Path) -> bool:
    if not weight_path.exists():
        return False
    try:
        from safetensors.torch import load_file

        state = load_file(str(weight_path))
        model_state = model.state_dict()
        # Allow partial loading (e.g., drop classifier head shape mismatch) so offline backbone weights are still used.
        compatible = {
            k: v
            for k, v in state.items()
            if k in model_state and tuple(model_state[k].shape) == tuple(v.shape)
        }
        if not compatible:
            return False
        model.load_state_dict(compatible, strict=False)
        return True
    except Exception:
        return False
