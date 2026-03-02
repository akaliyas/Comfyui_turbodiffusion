"""
Turbo 口型驱动：时轴对齐 + 轻量 audio_proj。
与 Multitalk 时轴约定一致；进入 audio_proj 前时间维 = 当前段视频帧数。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Any

import torch
import torch.nn as nn
import numpy as np


# ---------- §2 时轴对齐（与 Multitalk 一致，可复用或复现） ----------

def linear_interpolation_audio(
    features: torch.Tensor,
    input_fps: float,
    output_fps: float,
    output_len: Optional[int] = None,
) -> torch.Tensor:
    """
    将音频特征从 input_fps 插值到 output_fps 时间轴。
    features: [B, T, C] 或 [B, C, T]；内部按 [B, C, T] 做 interpolate，返回 [B, C, output_len]。
    """
    if features.dim() == 2:
        features = features.unsqueeze(0)
    if features.dim() == 3:
        # 时间维通常与 C 不同：T 为序列长，C 为特征维
        if features.shape[1] > features.shape[2]:
            features = features.transpose(1, 2)
    # [B, C, T]
    seq_len = features.shape[2] / float(input_fps)
    if output_len is None:
        output_len = int(seq_len * output_fps)
    out = torch.nn.functional.interpolate(
        features.float(),
        size=output_len,
        align_corners=True,
        mode="linear",
    )
    return out.to(dtype=features.dtype)


def get_sample_indices_audio(
    original_fps: float,
    total_frames: int,
    target_fps: float,
    num_sample: int,
    fixed_start: Optional[int] = None,
) -> np.ndarray:
    """按目标 fps 在时间轴上均匀取 num_sample 个帧下标（original_fps 空间）。"""
    required_duration = num_sample / target_fps
    required_origin_frames = int(np.ceil(required_duration * original_fps))
    if required_duration > total_frames / original_fps:
        raise ValueError("required_duration must be less than video length")
    if fixed_start is not None and fixed_start >= 0:
        start_frame = fixed_start
    else:
        max_start = total_frames - required_origin_frames
        if max_start < 0:
            raise ValueError("video length is too short")
        start_frame = int(np.random.randint(0, max_start + 1))
    start_time = start_frame / original_fps
    end_time = start_time + required_duration
    time_points = np.linspace(start_time, end_time, num_sample, endpoint=False)
    frame_indices = np.round(np.array(time_points) * original_fps).astype(int)
    frame_indices = np.clip(frame_indices, 0, total_frames - 1)
    return frame_indices


def get_audio_embed_bucket_fps_turbo(
    audio_embed: torch.Tensor,
    fps: int = 16,
    batch_frames: int = 81,
    m: int = 0,
    video_rate: int = 30,
) -> Tuple[torch.Tensor, int]:
    """
    与 Multitalk get_audio_embed_bucket_fps 一致：在 video_rate 的音频上按 target_fps 采样，
    得到与 batch_frames 一一对应的 bucket。返回 (bucket_tensor, min_batch_num)。
    audio_embed: [num_layers, audio_frame_num, audio_dim] 或 [1, audio_frame_num, audio_dim]
    """
    num_layers, audio_frame_num, audio_dim = audio_embed.shape
    return_all_layers = num_layers > 1
    scale = video_rate / fps
    min_batch_num = int(audio_frame_num / (batch_frames * scale)) + 1
    bucket_num = min_batch_num * batch_frames
    padd_audio_num = math.ceil(min_batch_num * batch_frames / fps * video_rate) - audio_frame_num
    batch_idx = get_sample_indices_audio(
        original_fps=float(video_rate),
        total_frames=audio_frame_num + padd_audio_num,
        target_fps=float(fps),
        num_sample=bucket_num,
        fixed_start=0,
    )
    audio_sample_stride = int(video_rate / fps)
    batch_audio_eb = []
    for bi in batch_idx:
        if bi < audio_frame_num:
            chosen_idx = list(
                range(
                    bi - m * audio_sample_stride,
                    bi + (m + 1) * audio_sample_stride,
                    audio_sample_stride,
                )
            )
            chosen_idx = [max(0, c) for c in chosen_idx]
            chosen_idx = [min(audio_frame_num - 1, c) for c in chosen_idx]
            if return_all_layers:
                frame_audio_embed = audio_embed[:, chosen_idx].flatten(start_dim=-2, end_dim=-1)
            else:
                frame_audio_embed = audio_embed[0][chosen_idx].flatten()
        else:
            zero_shape = (num_layers, audio_dim * (2 * m + 1)) if return_all_layers else (audio_dim * (2 * m + 1),)
            frame_audio_embed = torch.zeros(
                zero_shape,
                device=audio_embed.device,
                dtype=audio_embed.dtype,
            )
        batch_audio_eb.append(frame_audio_embed)
    out = torch.stack(batch_audio_eb, dim=0)
    return out, min_batch_num


def align_audio_to_video_frames(
    audio_features: torch.Tensor,
    num_frames: int,
    video_rate: int = 30,
    target_fps: int = 16,
    input_fps: float = 50.0,
    source: str = "raw",
) -> torch.Tensor:
    """
    Turbo 侧时轴对齐：输出时间维 = num_frames（或与 num_frames 对应的 latent 步数约定）。
    - source="multitalk": 认为已对齐，只做长度校验/截断或 padding。
    - source="raw": 先 linear_interpolation 到 video_rate，再按 target_fps 取 num_frames 个点。
    返回 [B, num_frames, ...] 或 [B, num_frames, feat] 便于送入 audio_proj。
    """
    if source == "multitalk":
        # 上游已对齐；只保证时间维长度
        t = audio_features.shape[1]
        if t == num_frames:
            return audio_features
        if t > num_frames:
            return audio_features[:, :num_frames]
        # pad
        pad = num_frames - t
        return torch.nn.functional.pad(audio_features, (0, 0, 0, pad), value=0.0)

    # raw: 插值到与 num_frames 对应的长度（视频帧网格），得到 [B, num_frames, C]
    if audio_features.dim() == 2:
        audio_features = audio_features.unsqueeze(0)
    # [B, T, C] 或 [B, C, T]
    need_transpose = audio_features.dim() == 3 and audio_features.shape[1] > audio_features.shape[2]
    if need_transpose:
        audio_features = audio_features.transpose(1, 2)
    feats = linear_interpolation_audio(
        audio_features, input_fps, float(target_fps), output_len=num_frames
    )
    # feats: [B, C, num_frames] -> [B, num_frames, C]
    out = feats.permute(0, 2, 1)
    return out


# ---------- §3 轻量 audio_proj 模块 ----------

class TurboAudioProj(nn.Module):
    """
    轻量 audio_proj：输入已时轴对齐的 Wav2Vec 特征 [B, T, C_in]，
    输出 [B, T, context_tokens, output_dim] 或展平为 [B, T*context_tokens, output_dim] 供 audio_cross_attn 作 K/V。
    与 Wan AudioProjModel 输出约定对齐：output_dim=1536, context_tokens=16。
    """

    def __init__(
        self,
        input_dim: int,
        intermediate_dim: int = 512,
        output_dim: int = 1536,
        context_tokens: int = 16,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.context_tokens = context_tokens
        self.proj1 = nn.Linear(input_dim, intermediate_dim)
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, C_in] 已时轴对齐，T = 当前段视频帧数。
        返回: [B, T*context_tokens, output_dim] 供 cross-attn K/V。
        """
        B, T, C = x.shape
        x = torch.relu(self.proj1(x))
        x = torch.relu(self.proj2(x))
        x = self.proj3(x)
        x = x.view(B, T, self.context_tokens, self.output_dim)
        x = self.norm(x)
        x = x.view(B, T * self.context_tokens, self.output_dim)
        return x


# ---------- §4 condition 中 audio_emb 构造与写入 ----------

def build_audio_emb_for_condition(
    multitalk_embeds_or_features: Optional[Any],
    num_frames: int,
    audio_proj: Optional[TurboAudioProj] = None,
    video_rate: int = 30,
    target_fps: int = 16,
    input_fps: float = 50.0,
    source: str = "multitalk",
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    """
    在 core/节点侧构造 condition["audio_emb"]。
    - multitalk_embeds_or_features: 来自 209 的 MULTITALK_EMBEDS（dict 或 tensor）或原始 Wav2Vec 特征。
    - num_frames: 当前生成段视频帧数。
    - audio_proj: 已加载的 TurboAudioProj；若为 None 则只做时轴对齐并返回对齐后的特征（供后续 proj 在别处调用），
      若提供则返回 proj 后的 [B, L_audio, 1536]。
    无音频时返回 None。
    """
    if multitalk_embeds_or_features is None:
        return None
    if isinstance(multitalk_embeds_or_features, dict):
        # MULTITALK_EMBEDS 可能带 "audio_embed" / "encoded_audio_all_layers" 等
        emb = multitalk_embeds_or_features.get("audio_embed") or multitalk_embeds_or_features.get("encoded_audio_all_layers")
        if emb is None:
            return None
        if isinstance(emb, (list, tuple)):
            emb = torch.cat([e if isinstance(e, torch.Tensor) else torch.tensor(e) for e in emb], dim=0)
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)
    else:
        emb = multitalk_embeds_or_features
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb, dtype=torch.float32)
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)
    if device is not None:
        emb = emb.to(device)
    aligned = align_audio_to_video_frames(
        emb,
        num_frames=num_frames,
        video_rate=video_rate,
        target_fps=target_fps,
        input_fps=input_fps,
        source=source,
    )
    if audio_proj is None:
        return aligned
    # [B, T, ...] -> [B, T, C_in] 供 proj
    if aligned.dim() > 3:
        aligned = aligned.reshape(aligned.shape[0], aligned.shape[1], -1)
    return audio_proj(aligned)


def get_condition_with_audio(
    base_condition: dict,
    audio_emb: Optional[torch.Tensor],
) -> dict:
    """
    在已有 condition 上写入 audio_emb（独立键，不拼入 crossattn_emb）。
    供 turbo_i2v_core 或节点在调用 rcm_sampler 前合并。
    """
    out = dict(base_condition)
    out["audio_emb"] = audio_emb
    return out
