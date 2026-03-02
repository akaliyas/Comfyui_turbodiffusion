"""
§4 condition 构建扩展：在 base condition 上写入 audio_emb 的辅助接口。
当本仓与完整 Comfyui_turbodiffusion（含 turbodiffusion_vendor）一起使用时，
run_turbo_i2v 应在调用 rcm_sampler 前调用 get_condition_with_audio(base_condition, audio_emb)。
"""
from __future__ import annotations

from typing import Any, Optional

import torch

from .audio_conditioning import build_audio_emb_for_condition, get_condition_with_audio


def inject_audio_into_condition(
    condition: dict,
    audio_emb: Optional[torch.Tensor],
) -> dict:
    """
    在已有 condition 上写入 condition["audio_emb"] = audio_emb（无音频时 None）。
    供 turbo_i2v_core.run_turbo_i2v 或等效节点在调用 rcm_sampler 前调用。
    """
    return get_condition_with_audio(condition, audio_emb)
