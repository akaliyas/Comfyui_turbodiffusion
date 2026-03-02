"""
Turbo 数字人节点：可选 multitalk_embeds 输入，构造 condition["audio_emb"]。
当 turbo_i2v_core 存在时调用 run_turbo_i2v(..., audio_emb=...)；否则仅提供 conditioning 辅助与占位。
"""
from __future__ import annotations

from typing import Any, Optional

import torch

# 绝对导入：utils 必须作为 Comfyui_turbodiffusion.utils 可用
try:
    from Comfyui_turbodiffusion.utils.audio_conditioning import (
        build_audio_emb_for_condition,
        get_condition_with_audio,
        TurboAudioProj,
    )
except ImportError:
    # ComfyUI 加载时 __name__ 可能不是 "Comfyui_turbodiffusion"
    import sys
    import os
    _pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _pkg_dir not in sys.path:
        sys.path.insert(0, _pkg_dir)
    from utils.audio_conditioning import (
        build_audio_emb_for_condition,
        get_condition_with_audio,
        TurboAudioProj,
    )


# §5 节点 I/O：可选 multitalk_embeds / audio_features
TURBO_AUDIO_EMB_TYPE = "TURBO_AUDIO_EMB"


def _build_audio_emb(
    multitalk_embeds_or_features: Any,
    num_frames: int,
    video_rate: int = 30,
    target_fps: int = 16,
    source: str = "multitalk",
    audio_proj: Optional[TurboAudioProj] = None,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    """节点内调用：从 multitalk_embeds 或 audio_features 得到 audio_emb。"""
    return build_audio_emb_for_condition(
        multitalk_embeds_or_features,
        num_frames=num_frames,
        audio_proj=audio_proj,
        video_rate=video_rate,
        target_fps=target_fps,
        source=source,
        device=device,
    )


def get_condition_with_audio_emb(
    base_condition: dict,
    audio_emb: Optional[torch.Tensor],
) -> dict:
    """§4：在 base_condition 上写入 audio_emb（独立键）。供 turbo_i2v_core 或 sampler 使用。"""
    return get_condition_with_audio(base_condition, audio_emb)


class TurboAudioConditioning:
    """从 multitalk_embeds / audio_features 构造 audio_emb，供 Turbo 数字人节点写入 condition["audio_emb"]。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "multitalk_embeds": (TURBO_AUDIO_EMB_TYPE, {"default": None}),
            },
            "required": {
                "num_frames": ("INT", {"default": 81, "min": 1, "max": 4096, "step": 1}),
                "video_rate": ("INT", {"default": 30, "min": 1, "max": 60}),
                "target_fps": ("INT", {"default": 16, "min": 1, "max": 60}),
            },
        }

    RETURN_TYPES = (TURBO_AUDIO_EMB_TYPE,)
    FUNCTION = "build"
    CATEGORY = "conditioning/turbo"

    def build(self, num_frames, video_rate, target_fps, multitalk_embeds=None):
        if multitalk_embeds is None:
            return (None,)
        audio_emb = _build_audio_emb(
            multitalk_embeds,
            num_frames=num_frames,
            video_rate=video_rate,
            target_fps=target_fps,
            source="multitalk",
            audio_proj=None,
        )
        return (audio_emb,)


# 支持任意类型输入（209 输出可能是 dict 或 tensor）
class TurboAudioConditioningFromRaw:
    """从原始 multitalk_embeds（dict/tensor）构造 audio_emb。输入类型不限制，便于接 209。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "multitalk_embeds": ("MULTITALK_EMBEDS", {"default": None}),  # 209 输出或等价；类型名与 Wan 工作流一致
            },
            "required": {
                "num_frames": ("INT", {"default": 81, "min": 1, "max": 4096, "step": 1}),
                "video_rate": ("INT", {"default": 30, "min": 1, "max": 60}),
                "target_fps": ("INT", {"default": 16, "min": 1, "max": 60}),
            },
        }

    RETURN_TYPES = (TURBO_AUDIO_EMB_TYPE,)
    FUNCTION = "build"
    CATEGORY = "conditioning/turbo"

    def build(self, num_frames, video_rate, target_fps, multitalk_embeds=None):
        if multitalk_embeds is None:
            return (None,)
        audio_emb = _build_audio_emb(
            multitalk_embeds,
            num_frames=num_frames,
            video_rate=video_rate,
            target_fps=target_fps,
            source="multitalk",
            audio_proj=None,
        )
        return (audio_emb,)


NODE_CLASS_MAPPINGS = {
    "TurboAudioConditioning": TurboAudioConditioning,
    "TurboAudioConditioningFromRaw": TurboAudioConditioningFromRaw,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TurboAudioConditioning": "Turbo Audio Conditioning",
    "TurboAudioConditioningFromRaw": "Turbo Audio Conditioning (From Raw)",
}
