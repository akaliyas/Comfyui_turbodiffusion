"""
When CLIPLoader type is T5: convert WanVideo-style T5 state dict (blocks.*, token_embedding)
to ComfyUI/HuggingFace format so umT5 loads as T5_XXL. WAN type is left unchanged.
"""
import re
import logging
import torch
import os

log = logging.getLogger(__name__)


def _is_wanvideo_format_sd(sd):
    """True if state dict looks like WanVideo converted format (blocks.N.attn.*, token_embedding.weight)."""
    if not isinstance(sd, dict):
        return False
    has_blocks_attn = any(k.startswith("blocks.") and ".attn." in k for k in sd.keys())
    has_token_emb = "token_embedding.weight" in sd or "shared.weight" in sd
    # WanVideo format uses token_embedding.weight + blocks.* ; HuggingFace uses shared.weight + encoder.block.*
    if has_blocks_attn and "token_embedding.weight" in sd:
        return True
    if has_blocks_attn and "encoder.block." not in str(sd.keys()):
        return True
    return False


def _is_huggingface_t5_sd(sd):
    """True if state dict has ComfyUI/HuggingFace T5 keys (encoder.block.*, shared.weight)."""
    if not isinstance(sd, dict):
        return False
    return "encoder.block." in str(sd.keys()) and ("shared.weight" in sd or any("encoder.block." in k for k in sd.keys()))


def wanvideo_to_comfy_t5_sd(sd):
    """
    Convert WanVideo-style T5 state dict to ComfyUI/HuggingFace T5 format.
    WanVideo: token_embedding.weight, norm.weight, blocks.{n}.attn.*, blocks.{n}.norm1/norm2, blocks.{n}.ffn.*
    ComfyUI:  shared.weight, encoder.final_layer_norm.weight, encoder.block.{n}.layer.0.SelfAttention.*, encoder.block.{n}.layer.1.DenseReluDense.*
    
    Preserves non-weight keys like spiece_model (tokenizer data) if present.
    """
    out = {}
    for key, value in sd.items():
        # Preserve tokenizer data and other non-weight keys
        if key == "spiece_model" or key == "tokenizer" or not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        if key == "token_embedding.weight":
            out["shared.weight"] = value
            continue
        if key == "norm.weight":
            out["encoder.final_layer_norm.weight"] = value
            continue
        m = re.match(r"^blocks\.(\d+)\.(.+)$", key)
        if not m:
            out[key] = value
            continue
        n, rest = m.group(1), m.group(2)
        prefix = f"encoder.block.{n}."
        if rest.startswith("attn."):
            # attn.q.weight -> layer.0.SelfAttention.q.weight
            out[prefix + "layer.0.SelfAttention." + rest[len("attn."):]] = value
        elif rest.startswith("pos_embedding.embedding.weight"):
            out[prefix + "layer.0.SelfAttention.relative_attention_bias.weight"] = value
        elif rest == "norm1.weight":
            out[prefix + "layer.0.layer_norm.weight"] = value
        elif rest == "norm2.weight":
            out[prefix + "layer.1.layer_norm.weight"] = value
        elif rest.startswith("ffn."):
            # ffn.gate.0.weight -> layer.1.DenseReluDense.wi_0.weight
            # ffn.fc1.weight -> layer.1.DenseReluDense.wi_1.weight
            # ffn.fc2.weight -> layer.1.DenseReluDense.wo.weight
            ffn = rest[4:]
            if ffn == "gate.0.weight":
                out[prefix + "layer.1.DenseReluDense.wi_0.weight"] = value
            elif ffn == "fc1.weight":
                out[prefix + "layer.1.DenseReluDense.wi_1.weight"] = value
            elif ffn == "fc2.weight":
                out[prefix + "layer.1.DenseReluDense.wo.weight"] = value
            else:
                out[key] = value
        else:
            out[key] = value
    return out


def convert_wan_clip_data_if_needed(clip_data, clip_type):
    """
    When clip_type is T5 (TurboWan), convert any state dict in clip_data that is in WanVideo format
    to ComfyUI T5 format so detect_te_model() returns T5_XXL and loading succeeds.
    Only runs for type T5; WAN type is not modified.
    Modifies clip_data in place; returns clip_data.
    
    If spiece_model is missing after conversion, attempts to load from default tokenizer path.
    """
    try:
        comfy_sd = __import__("comfy.sd", fromlist=["CLIPType", "detect_te_model"])
    except Exception:
        return clip_data
    t5_type = getattr(comfy_sd.CLIPType, "T5", None)
    if t5_type is None or clip_type != t5_type:
        return clip_data
    for i, sd in enumerate(clip_data):
        if not isinstance(sd, dict):
            continue
        te_model = comfy_sd.detect_te_model(sd)
        if te_model is not None:
            continue
        if _is_wanvideo_format_sd(sd):
            log.info("Comfyui_turbodiffusion: Converting WanVideo-format T5 state dict to ComfyUI format (type=t5).")
            converted_sd = wanvideo_to_comfy_t5_sd(sd)
            # If spiece_model is missing, try to load from default tokenizer path (like WanVideoWrapper does)
            if "spiece_model" not in converted_sd:
                try:
                    # Try to find tokenizer in ComfyUI-WanVideoWrapper configs
                    # T5_tokenizer is a directory containing spiece.model file
                    wanvideo_wrapper_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "ComfyUI-WanVideoWrapper", "configs", "T5_tokenizer")
                    spiece_model_file = os.path.join(wanvideo_wrapper_dir, "spiece.model")
                    if os.path.exists(spiece_model_file) and os.path.isfile(spiece_model_file):
                        log.info(f"Comfyui_turbodiffusion: Loading tokenizer from {spiece_model_file}")
                        import sentencepiece
                        sp = sentencepiece.SentencePieceProcessor(model_file=spiece_model_file)
                        converted_sd["spiece_model"] = torch.ByteTensor(list(sp.serialized_model_proto()))
                    else:
                        log.warning(f"Comfyui_turbodiffusion: spiece_model not found in state dict and tokenizer file not found at {spiece_model_file}. Tokenizer may fail to load.")
                except Exception as e:
                    log.warning(f"Comfyui_turbodiffusion: Failed to load default tokenizer: {e}")
            clip_data[i] = converted_sd
    return clip_data
