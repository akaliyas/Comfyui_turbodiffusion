# Comfyui_turbodiffusion: Turbo I2V + 口型驱动扩展
# 提供时轴对齐、audio_proj、condition 扩展与数字人节点（可选 multitalk_embeds）。

import importlib
import logging
import os
import sys

# ComfyUI 用路径作 sys_module_name 加载时无 __path__/__package__，子模块相对导入会失败
_pkg_dir = os.path.dirname(os.path.abspath(__file__))
if not getattr(sys.modules.get(__name__), "__path__", None):
    sys.modules[__name__].__path__ = [_pkg_dir]

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

def _register_nodes(module_path: str, name: str, optional: bool = True) -> None:
    """与 WanVideoWrapper 一致：用 import_module(module_path, package=__name__) 注册节点。"""
    try:
        mod = importlib.import_module(module_path, package=__name__)
        NODE_CLASS_MAPPINGS.update(getattr(mod, "NODE_CLASS_MAPPINGS", {}))
        NODE_DISPLAY_NAME_MAPPINGS.update(getattr(mod, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    except Exception as e:
        if optional:
            logging.warning(f"[Comfyui_turbodiffusion] {name} not available: {e}")
        else:
            raise

# 口型 conditioning 节点
_register_nodes("nodes.digital_human", "digital_human", optional=True)
# Turbo 主节点（依赖 turbodiffusion_vendor）
_register_nodes("nodes.turbowan_model_loader", "turbowan_model_loader", optional=True)
_register_nodes("nodes.turbowan_inference", "turbowan_inference", optional=True)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
