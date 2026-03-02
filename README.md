# ComfyUI TurboDiffusion I2V

基于 [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion) 的 ComfyUI 自定义节点，用于图生视频（Image-to-Video, I2V），支持双专家采样与 SLA 注意力优化。

## 功能特性

- ✅ **完整 I2V 流程**：单节点完成文本编码、VAE 编码、双专家采样与解码
- ✅ **SLA 注意力**：稀疏线性注意力（Sparse Linear Attention）优化，推理约快 2–3 倍
- ✅ **量化模型**：支持 int8 分块量化 .pth 模型
- ✅ **双专家采样**：高/低噪声模型自动切换
- ✅ **显存管理**：自动加载/卸载模型，提高显存利用率
- ✅ **内嵌代码**：无需单独安装 TurboDiffusion 依赖

## 环境要求

- **GPU**：NVIDIA RTX 3090/4090 或更高（12GB+ 显存）
- **软件**：Python >= 3.9，PyTorch >= 2.0，ComfyUI

## 安装

1. 进入 ComfyUI 的 custom_nodes 目录：
```bash
cd ComfyUI/custom_nodes/
```

2. 克隆本仓库：
```bash
git clone https://github.com/anveshane/Comfyui_turbodiffusion.git
```

## 依赖

使用前请安装以下 Python 依赖：

```bash
pip install einops loguru omegaconf pandas
```

3. 重启 ComfyUI

## 所需模型

下载后放入 ComfyUI 对应模型目录：

### 1. 扩散模型（`ComfyUI/models/diffusion_models/`）
- `TurboWan2.2-I2V-A14B-high-720P-quant.pth`
- `TurboWan2.2-I2V-A14B-low-720P-quant.pth`

下载地址：[TurboDiffusion Model](https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P)

### 2. VAE（`ComfyUI/models/vae/`）
- `wan_2.1_vae.safetensors`（或 `.pth`）

### 3. 文本编码器（`ComfyUI/models/clip/` 或 `text_encoders/`）
- `umt5-xxl_fp8_scaled.safetensors`（或 `.pth`）

## 工作流

工作流共使用 8 个节点：

1. **TurboWanModelLoader** → 加载高噪声模型（带 SLA 注意力的 .pth）
2. **TurboWanModelLoader** → 加载低噪声模型（带 SLA 注意力的 .pth）
3. **CLIPLoader** → 加载 umT5-xxl 文本编码器
4. **CLIPTextEncode** → 创建文本提示
5. **TurboWanVAELoader** → 加载 Wan2.1 VAE（支持时序的视频 VAE）
6. **LoadImage** → 加载起始图
7. **TurboDiffusionI2VSampler** → 完整推理（约 60–90 秒采样 77 帧）
8. **TurboDiffusionSaveVideo** → 保存为 MP4/GIF/WebM

完整工作流见 `turbowan_workflow.json`。

## 节点说明

### TurboWanModelLoader
加载带 SLA 注意力优化的量化 .pth TurboDiffusion 模型。

**输入**：
- `model_name`：来自 diffusion_models/ 的模型文件
- `attention_type`：`"sla"`（推荐）、`"sagesla"`（需 SpargeAttn）或 `"original"`
- `sla_topk`：稀疏注意力的 top-k 比例（默认 0.1）

**输出**：
- `MODEL`：已加载的 TurboDiffusion 模型

### TurboWanVAELoader
加载支持视频编解码的 Wan2.1 VAE。

**输入**：
- `vae_name`：来自 models/vae/ 的 VAE 文件

**输出**：
- `VAE`：带时序支持的 Wan2pt1VAEInterface 对象

**说明**：与 ComfyUI 标准 VAELoader 不同。Wan VAE 处理视频帧 (B, C, T, H, W) 并有时序压缩，标准 VAE 仅处理图像 (B, C, H, W)。

### TurboDiffusionI2VSampler
双专家采样的完整 I2V 推理。

**输入**：
- `high_noise_model`：来自 TurboWanModelLoader 的高噪声专家
- `low_noise_model`：来自 TurboWanModelLoader 的低噪声专家
- `conditioning`：来自 CLIPTextEncode 的文本条件
- `vae`：来自 VAELoader 的 VAE
- `image`：起始图
- `num_frames`：生成帧数（须为 8n+1，如 49、77、121）
- `num_steps`：采样步数（1–4，推荐 4）
- `resolution`：`"480"`、`"480p"`、`"512"`、`"720"`、`"720p"`（见下方说明）
- `aspect_ratio`：16:9、9:16、4:3、3:4、1:1
- `boundary`：模型切换时间步（推荐 0.9）
- `sigma_max`：rCM 初始 sigma（推荐 200）
- `seed`：随机种子
- `use_ode`：ODE 与 SDE 采样（false = 推荐 SDE）

**输出**：
- `frames`：生成的视频帧 (B*T, H, W, C)

**分辨率说明**：
- `"480"`：480×480（1:1）、640×480（4:3）等 —— **显存更低**
- `"480p"`：640×640（1:1）、832×480（16:9）等 —— 显存更高
- 低显存（8–12GB）：用 `"480"` + 49 帧
- 中显存（16GB）：用 `"480p"` + 77 帧或 `"720p"` + 49 帧
- 高显存（24GB+）：用 `"720p"` + 77 帧及以上

**工作流程**：
1. 从 conditioning 提取文本嵌入
2. 用 VAE 编码起始图
3. 构建带 mask 与编码潜变量的 conditioning 字典
4. 用 seed 初始化噪声
5. 加载 high_noise_model → 采样 0 到 boundary 步 → 卸载
6. 加载 low_noise_model → 采样 boundary 到 num_steps 步 → 卸载
7. 用 VAE 解码最终潜变量
8. 以 ComfyUI IMAGE 格式返回帧

### TurboDiffusionSaveVideo
将帧序列保存为视频文件。

**输入**：
- `frames`：采样器输出的视频帧
- `filename_prefix`：输出文件名前缀
- `fps`：帧率（默认 24）
- `format`：`"mp4"`、`"gif"` 或 `"webm"`
- `quality`：压缩质量（默认 8）
- `loop`：是否循环（用于 GIF）

## 性能

在 RTX 3090 上使用 SLA 注意力时：
- 720p、77 帧、4 步：约 60–90 秒
- 比原始注意力快约 2–3 倍
- 自动卸载下约 12–15GB 显存

## 技术细节

### 架构
- **模型**：TurboDiffusion Wan2.2-A14B（I2V，14B 参数）
- **量化**：分块 int8，自动反量化
- **注意力**：SLA（Sparse Linear Attention）带来约 2–3 倍加速
- **采样**：rCM（Rectified Consistency Model）双专家切换
- **VAE**：Wan2.1 VAE（16 通道潜变量）
- **文本编码器**：umT5-xxl

### 双专家采样
1. **高噪声模型**（步 0 → boundary）：生成粗粒度运动与结构
2. **低噪声模型**（步 boundary → num_steps）：细化细节与画质
3. **Boundary**（默认 0.9）：在采样的 90% 处切换（例如 4 步中的第 3.6 步）

### 显存管理

**ComfyUI 集成**：
- VAE 使用与 ComfyUI 兼容的设备管理封装
- 自动加载/卸载与 ComfyUI 模型管理系统集成
- VAE 编码前会调用 `comfy.model_management.unload_all_models()`
- VAE 在编解码时自动移至 GPU，完成后回到 CPU

**手动管理**：
- 扩散模型初始在 CPU
- 采样时同一时刻仅一个扩散模型在 GPU
- 每个采样阶段结束后自动卸载
- 文本嵌入在需要用于 conditioning 前保持在 CPU

## 故障排除

**「ModuleNotFoundError」**：安装后重启 ComfyUI

**「Model not found」**：确认模型文件在正确的 ComfyUI 目录中

**CUDA OOM**：降低分辨率或帧数

**速度慢**：确认 `attention_type` 为 `"sla"`（而非 `"original"`）

**「TurboDiffusionI2VSampler」缺失**：确认所有 vendored 文件已复制（turbodiffusion_vendor/）

## 加速模式说明

在本机（Windows + ComfyUI + NVIDIA GPU）测试中，仅以下配置稳定可用：

- **加速**：`sla`
- **执行模式**：`layerwise_gpu`

其他加速选项（`original`、`sagesla`）及其他执行模式在本环境中可能无法加载或出现运行时错误。  
这与环境相关因素（CUDA / PyTorch / 驱动 / 显存行为）有关。

根据硬件与软件环境，部分用户可能可使用其他模式；在本机仅 **`sla + layerwise_gpu`** 稳定可用。

## 致谢

- [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion) by THU-ML
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) by comfyanonymous

## 许可证

Apache 2.0（与 TurboDiffusion 相同）
