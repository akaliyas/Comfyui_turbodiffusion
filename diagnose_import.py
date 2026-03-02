#!/usr/bin/env python3
"""
Comfyui_turbodiffusion 导入诊断脚本
在 ComfyUI 根目录或 custom_nodes 同级执行：
  python custom_nodes/Comfyui_turbodiffusion/diagnose_import.py
或在任意位置（需 ComfyUI 在 PYTHONPATH）：
  python -m custom_nodes.Comfyui_turbodiffusion.diagnose_import
"""
import sys
import os

# 确保 custom_nodes 在 path 中（与 ComfyUI 加载方式一致）
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_cn = os.path.join(_root, "custom_nodes")
if _cn not in sys.path:
    sys.path.insert(0, _cn)
if _root not in sys.path:
    sys.path.insert(0, _root)
os.chdir(_root)

def step(name, fn):
    try:
        fn()
        print(f"[OK] {name}")
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        import traceback
        traceback.print_exc()
        return False

print("=== Comfyui_turbodiffusion 导入诊断 ===\n")
all_ok = True

# 1. 基础依赖
def check_deps():
    import torch
    import numpy
    print(f"  torch={torch.__version__}, numpy={numpy.__version__}")

all_ok &= step("1. torch/numpy", check_deps)

# 2. audio_conditioning（__init__ 首行会导入）
def check_audio():
    from Comfyui_turbodiffusion.utils.audio_conditioning import (
        TurboAudioProj,
        align_audio_to_video_frames,
    )
    print(f"  TurboAudioProj, align_audio_to_video_frames")

all_ok &= step("2. utils.audio_conditioning", check_audio)

# 3. digital_human（__init__ try 块）
def check_digital_human():
    from Comfyui_turbodiffusion.nodes import digital_human
    dm = getattr(digital_human, "NODE_CLASS_MAPPINGS", {})
    print(f"  nodes: {list(dm.keys())}")

all_ok &= step("3. nodes.digital_human", check_digital_human)

# 4. turbodiffusion_vendor（turbowan_model_loader 会触发）
def check_vendor_modify():
    from Comfyui_turbodiffusion.turbodiffusion_vendor.inference.modify_model import (
        select_model,
        replace_attention,
        replace_linear_norm,
    )
    print(f"  select_model, replace_attention, replace_linear_norm")

all_ok &= step("4. turbodiffusion_vendor.inference.modify_model", check_vendor_modify)

# 5. turbowan_inference 依赖（rcm tokenizer, cm_sampler）
def check_vendor_rcm():
    from Comfyui_turbodiffusion.turbodiffusion_vendor.rcm.datasets.utils import VIDEO_RES_SIZE_INFO
    from Comfyui_turbodiffusion.turbodiffusion_vendor.rcm.tokenizers.wan2pt1 import Wan2pt1VAEInterface
    from Comfyui_turbodiffusion.turbodiffusion_vendor.rcm.cm_sampler import rcm_sampler
    print(f"  VIDEO_RES_SIZE_INFO, Wan2pt1VAEInterface, rcm_sampler")

all_ok &= step("5. turbodiffusion_vendor.rcm (sampler/tokenizer)", check_vendor_rcm)

# 6. turbowan 节点（当前 __init__ 未加载，应为缺失项）
def check_turbowan():
    from Comfyui_turbodiffusion.nodes.turbowan_model_loader import TurboWanModelLoader
    from Comfyui_turbodiffusion.nodes.turbowan_inference import TurboDiffusionI2VSampler
    print(f"  TurboWanModelLoader, TurboDiffusionI2VSampler")

all_ok &= step("6. nodes.turbowan_* (ModelLoader, I2VSampler)", check_turbowan)

print("\n" + ("=== 全部通过 ===" if all_ok else "=== 存在失败，请根据上述 traceback 排查 ==="))
