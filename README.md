<div align="center">

# RVC20260718_use_CPU

面向 Windows 的纯 CPU RVC 变声整合仓库（基于 RVC-Project/Retrieval-based-Voice-Conversion-WebUI 的本地分支）

</div>

> 本分支针对**没有 NVIDIA 显卡**的 Windows 机器调优（实机：i7-13620H / 16GB / Intel 核显）。
> DirectML(DML) 在该环境下实测表现很差，已默认禁用；推理统一走纯 CPU。

## 本分支新增 / 改动

### 1. 独立实时变声程序 v2（推荐）

- 文件：`realtime_v2.pyi`、启动脚本 `go-realtime_v2.bat`
- 纯 Python + Tkinter 原生界面，不需要 DAW / VST 宿主，也不需要浏览器 Gradio；
  麦克风 → RVC 推理 → 耳机/扬声器，或输出到虚拟声卡给 OBS、Discord、游戏、语音软件使用。
- 音频架构：PortAudio 回调只做数据拷贝，通过无锁共享内存环形缓冲和独立 `spawn` 推理子进程通信，
  GIL / GC / torch 初始化不会卡住音频线程。
- 强制纯 CPU 优化：`CUDA_VISIBLE_DEVICES=-1`、`DIRECTML_DISABLE=1`、`RVC_CUDA_GRAPH=0`，
  `OMP/MKL/OPENBLAS/NUMEXPR/VECLIB` 统一 6 线程，`start /affinity FFF` 绑定 P 核。
  （i7-13620H 实测 6 线程比 12 线程更快。）
- **ONNX Runtime CPU 解码器加速**：把 HiFi-GAN 解码器导出为动态 shape ONNX 并用 ORT CPUExecutionProvider 运行，
  首次使用某模型时自动导出并缓存到 `configs/onnx_cache/<模型名>_dec_v1.onnx`，之后直接复用；
  `FORMANT != 0` 或 ONNX 运行异常时自动回退 PyTorch 解码器；设置环境变量 `RVC_V2_ORT_DEC=0` 可关闭。
- 实时参数：`PITCH / FORMANT / INDEX / RMS MIX / GATE / F0 METHOD / OUTPUT` 拖动立即生效，无需重启；
  `BLOCK / CROSSFADE / CONTEXT / 采样率` 修改后点“启动/重载引擎”生效。
- 状态栏显示每块推理耗时、掉块/欠载计数、算法延迟估算（2×BLOCK）与驱动延迟估算。
- 界面配置保存到 `configs/realtime_v2.json`（本仓库已加入 `.gitignore`）。

### 2. VST2 / VST3 插件（RVCRealtimeVST/）

- 与 v2 共用同一套 RVC 推理桥接思路，可在 FL Studio 等任意 64 位 VST2/VST3 宿主中加载；
- 插件界面选择 `RVC ROOT`、`PYTHON`、`MODEL`、`INDEX`，打开 `ENGINE` 开始加载模型；
- `RVCRealtimeVST/worker/rvc_worker.py` 已同步 ONNX Runtime CPU 解码器加速和默认 6 线程，
  缓存与回退策略和 v2 完全一致；不需要重新编译 DLL/VST3，替换 worker 脚本重启宿主即可生效。
- VST 的下载/编译/安装方式见 `RVCRealtimeVST/README.md`（编译产物与 runtime 不在本仓库）。

### 3. ONNX 依赖说明

- 运行时使用打包好的 `runtime\python.exe`（Python 3.12 x64）或自行安装依赖；
- `onnxruntime` 已随依赖安装；解码器导出需要 `onnx` 包：

```powershell
runtime\python.exe -m pip install onnx
```

- 若 `onnx` 或 `onnxruntime` 缺失，程序会自动回退到纯 PyTorch 解码，不影响正常使用，只是推理稍慢。
- 注意：onnx 较新版本可能把 numpy 升级到 2.x；本整合包已验证版本为 numpy 1.26.4 + ml_dtypes 0.5.4 + onnx 1.24.0，
  如遇导入冲突请固定：`pip install "numpy==1.26.4" "ml_dtypes==0.5.4"`。

## 快速开始（独立实时变声 v2）

1. 双击根目录的 `go-realtime_v2.bat`；
2. 在界面选择 MODEL（`assets/weights/*.pth`，可选 INDEX）、采样率（通常 48000）以及输入/输出设备；
3. 需要把变声结果给其他软件用时，把输出设备选成虚拟声卡（如 VB-Cable）的输入；
4. 点击 **启动 / 重载引擎**，等待状态出现 `运行中 | 推理 xx ms ...`；
5. 建议戴耳机监听，避免外放回授；游戏/直播时可按需调整 `PITCH`（男转女约 +8~+12，女转男约 -8~-12）。

### CPU 参数建议（i7-13620H 实测参考）

| BLOCK | 6 线程推理总耗时 | 其中 Decoder | HuBERT | TextEncoder | F0 |
| --- | --- | --- | --- | --- | --- |
| 500 ms (context 1200) | ~554 ms | ~335 ms | ~147 ms | ~51 ms | ~3 ms |
| 250 ms (context 1200) | ~383 ms | ~202 ms | ~119 ms | ~46 ms | ~3 ms |
| 130 ms (context 1200) | ~295 ms | ~131 ms | ~112 ms | ~39 ms | ~2 ms |

- **BLOCK 必须大于单块推理耗时**，否则会掉块/欠载（表现为“声音演算不足”/断音）；CPU 模式下 Decoder 是最大瓶颈。
- 想降延迟：先降 `CONTEXT`（如 800ms），再逐步降低 `BLOCK`，同时观察状态栏的推理耗时与掉块计数。
- `F0 METHOD` 用 PM 或 FCPE，RMVPE 更慢；`INDEX` 不需要时留空或设为 0；`CROSSFADE` 40ms 即可（实际上限 40ms）。
- 模型方面优先试 32k/40k 采样率、v1(256维) 模型，比 48k/v2 模型更省 CPU。
- 已知 ONNX 解码器可把 Decoder 耗时降低约三分之一（同一模型下实测 ORT 比 PyTorch eager 快约 1.5 倍）；
  ORT 动态 int8 量化在本机反而更慢，已不在代码中启用。

## 原入口（WebUI / realtime_gui）

- `go-webui.bat`：启动训练/推理 WebUI（内含本分支 CPU 优化）；
- `go-realtime_gui.bat`：原版 Gradio 实时变声界面（纯 CPU、DirectML 关闭）；
- 原版 `realtime_gui.py` 推理在音频回调里执行，延迟和稳定性不如新的 `realtime_v2.pyi`，建议优先用 v2。

## 环境与模型目录

- 推荐直接使用整合包自带的 `runtime\python.exe`（Python 3.12 x64）；从零配置时：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirments_cpu_py312.txt
```

- 模型相关目录（v2 会自动扫描）：

```text
assets/hubert_base/           # Hubert 底模（config.json/preprocessor_config.json/pytorch_model.bin）
assets/rmvpe/rmvpe.pt         # F0 底模
assets/weights/*.pth          # 用户 RVC 模型
logs/**/*.index               # 用户检索索引（v2 递归扫描，可留空）
configs/onnx_cache/           # ONNX 解码器缓存（自动生成，已忽略）
```

- 模型可从 [Hugging Face 仓库](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main) 获取；
  FFmpeg/FFprobe 如需使用可将 `ffmpeg.exe`、`ffprobe.exe` 放到根目录。
- 原 WebUI 的 `go-webui.bat` 使用 CPU 依赖 `requirments_cpu_py312.txt`，并默认禁用了 DML。

## 许可证与致谢

本分支代码基于 RVC-Project 的 Retrieval-based-Voice-Conversion-WebUI（MIT），并保留原项目及第三方组件许可；
底层模型来自 lj1995/VoiceConversionWebUI 等开源项目。
参考项目：ContentVec、VITS、HiFi-GAN、Gradio、FFmpeg、Ultimate Vocal Remover、pymss、audio-slicer、RMVPE。

原始项目：https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI

