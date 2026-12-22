#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""RVC Realtime v2 - 独立实时变声程序（纯 Python 版）。

架构：
  * 当前进程：Tk 界面 + PortAudio 音频回调。回调只做一件事——把音频块
    搬进/搬出无锁共享内存环形缓冲，绝不做推理。
  * 推理子进程：加载 RVC 模型并完成全部重活（分块推理、重采样、SOLA），
    这样 GIL、GC、torch 初始化都不会卡住音频线程。

运行：runtime\python.exe -I realtime_v2.pyi，或直接双击 go-realtime_v2.bat
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 配置文件：保存上次使用的模型、设备与参数
CFG_FILE = ROOT / "configs" / "realtime_v2.json"
# 环形缓冲的槽位数：音频线程与推理进程之间最多暂存 4 个 block
# 槽位越少延迟越低，太小则容易掉块/欠载
SLOTS = 4
# 界面上的 F0 方法名称，对应 RVC 内部的方法名
F0_NAMES = ("RMVPE", "FCPE", "PM")
F0_KEYS = ("rmvpe", "fcpe", "pm")
# 索引下拉框里表示“不使用索引”的占位项
NO_INDEX = "(无)"

# 默认参数：BLOCK 130ms 对应算法延迟约 260ms；
# CPU 机器建议把 CONTEXT 降到 800~1000 之后再往下试小一点的 BLOCK
DEFAULT_CFG = {
    "model": "", "index": NO_INDEX, "input_device": "", "output_device": "",
    "sample_rate": 48000, "block_ms": 130, "crossfade_ms": 40, "context_ms": 1200,
    "f0_method": "PM", "wasapi_exclusive": False, "threads": 6,
    "pitch": 0.0, "formant": 0.0, "index_rate": 0.0, "rms_mix": 0.5,
    "gate_db": -60.0, "output_db": 0.0,
}


# ---------- 配置读写 ----------
def load_cfg():
    """读取上次保存的配置，文件不存在或损坏时回退为默认值。"""
    cfg = dict(DEFAULT_CFG)
    try:
        if CFG_FILE.exists():
            data = json.loads(CFG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
    except Exception:
        pass
    return cfg


def save_cfg(cfg):
    """把当前配置写回 configs/realtime_v2.json。"""
    try:
        CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CFG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def scan_models():
    """扫描 assets/weights 下所有可用的 .pth 模型。"""
    try:
        return sorted((ROOT / "assets" / "weights").rglob("*.pth"))
    except Exception:
        return []


def scan_indexes():
    """扫描 logs 下所有 .index 检索索引（包括训练子目录）。"""
    try:
        return sorted((ROOT / "logs").rglob("*.index"))
    except Exception:
        return []


# ---------- Windows 进程/线程调度优化 ----------
def _set_process_priority(high=True):
    """设置当前进程优先级（界面进程用 ABOVE_NORMAL，推理进程用 HIGH）。"""
    if os.name != "nt":
        return
    try:
        import psutil
        p = psutil.Process(os.getpid())
        try:
            p.nice(psutil.HIGH_PRIORITY_CLASS if high else psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    except Exception:
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x80 if high else 0x4000)
        except Exception:
            pass


def _setup_inference_process():
    """推理进程：提高优先级，并把 CPU 亲和性设到前 12 个逻辑处理器（P 核）。"""
    if os.name != "nt":
        return
    n = min(12, os.cpu_count() or 1)
    try:
        import psutil
        p = psutil.Process(os.getpid())
        try:
            p.nice(psutil.HIGH_PRIORITY_CLASS)
        except Exception:
            pass
        try:
            p.cpu_affinity(list(range(n)))
        except Exception:
            pass
    except Exception:
        pass


def _audio_thread_realtime():
    """把 PortAudio 回调线程设为 Time-Critical，并绑到 P 核，减少音频抖动。"""
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.SetThreadPriority(k32.GetCurrentThread(), 15)
        n = min(12, os.cpu_count() or 1)
        k32.SetThreadAffinityMask(k32.GetCurrentThread(), int((1 << n) - 1))
    except Exception:
        pass


class RVCStreamEngine:
    """RVC 流式推理引擎：与 VST worker 相同的“分块 + 上下文 + SOLA”流水线。

    每次 process() 吃进一个 block（按 sample_rate 与 block_ms 换算出的帧数），
    返回等长的变声块；块与块之间用 SOLA 重叠拼接，避免拼接处爆音。
    """

    def __init__(self, cfg):
        # 切到整合包根目录，rtrvc 内部依赖相对路径导入 configs/、infer/、tools/
        root = cfg["rvc_root"]
        os.chdir(root)
        if root not in sys.path:
            sys.path.insert(0, root)

        # 延迟导入 torch/librosa 等重库，确保子进程先设置好线程数环境变量
        import librosa
        import torch
        import torch.nn.functional as F
        import torchaudio.transforms as tat
        from configs.config import Config
        from infer import rtrvc
        from tools.cuda_graph import run_cuda_graph

        self.librosa = librosa
        self.torch = torch
        self.F = F
        self.tat = tat
        self.run_cuda_graph = run_cuda_graph

        # 限制 PyTorch 的算力线程数（实测 6 线程优于 12 线程：AVX2 卷积吃 HT 收益有限）
        try:
            torch.set_num_threads(max(1, int(cfg.get("threads") or 6)))
        except Exception:
            pass
        # 进程内推理不需要 inter-op 线程池；抑制非规格化数造成的 CPU 停顿
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        try:
            torch.set_flush_denormal(True)
        except Exception:
            pass

        # ---- 按采样率把毫秒参数换算成帧数：zc = 10ms 对应的采样帧数 ----
        self.sample_rate = int(cfg["sample_rate"])
        self.block_ms = float(cfg["block_ms"])
        self.crossfade_ms = float(cfg["crossfade_ms"])
        self.extra_ms = float(cfg["context_ms"])
        self.zc = max(1, self.sample_rate // 100)
        self.block_frame = int(round(self.block_ms / 1000 * self.sample_rate / self.zc) * self.zc)
        self.block_frame_16k = 160 * self.block_frame // self.zc
        self.crossfade_frame = int(round(self.crossfade_ms / 1000 * self.sample_rate / self.zc) * self.zc)
        self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
        self.effective_crossfade_ms = 1000.0 * self.sola_buffer_frame / self.sample_rate
        self.sola_search_frame = self.zc
        self.extra_frame = int(round(self.extra_ms / 1000 * self.sample_rate / self.zc) * self.zc)

        # ---- 读取整合包配置并加载 RVC 模型（Hubert、生成器、可选索引）----
        self.config = Config()
        model_path = str(Path(cfg["model_path"]).resolve())
        index_path = str(Path(cfg["index_path"]).resolve()) if cfg.get("index_path") else ""
        index_rate = float(cfg.get("index_rate", 0.0))
        if not index_path:
            index_rate = 0.0
        self.index_path = index_path
        self.rvc = rtrvc.RVC(
            float(cfg.get("pitch", 0.0)), float(cfg.get("formant", 0.0)),
            model_path, index_path, index_rate, self.config, None,
        )
        # ---- 实时算法优化：HuBERT 局部特征缓存 + TextEncoder 上下文截短 ----
        # 环境变量 RVC_HUBERT_OV_FRAMES=0 / RVC_TEXT_TRIM_FRAMES=0 可分别关闭
        try:
            self.rvc._realtime_feat_cache_ov = int(os.environ.get("RVC_HUBERT_OV_FRAMES", "60") or 60)
        except Exception:
            self.rvc._realtime_feat_cache_ov = 0
        try:
            self.rvc.net_g._realtime_text_trim_frames = int(os.environ.get("RVC_TEXT_TRIM_FRAMES", "40") or 40)
        except Exception:
            pass
        # ---- 可选加速：把 HiFi-GAN 解码器换成 ONNX Runtime CPU 执行 ----
        # 解码器占 CPU 推理时间的大头；导出失败或运行异常时自动回退 PyTorch
        self.threads_hint = max(1, int(cfg.get("threads") or 6))
        self.ort_dec_enabled = False
        try:
            self._setup_ort_decoder(model_path)
        except Exception:
            traceback.print_exc()
            self.ort_dec_enabled = False

        # ---- 预分配所有滑动窗口、重采样和交叉淡化缓冲，推理时不再动态分配内存 ----
        total_frames = self.extra_frame + self.crossfade_frame + self.sola_search_frame + self.block_frame
        self.input_wav = torch.zeros(total_frames, device=self.config.device, dtype=torch.float32)
        self.input_wav_res = torch.zeros(160 * total_frames // self.zc, device=self.config.device, dtype=torch.float32)
        self.rms_buffer = np.zeros(4 * self.zc, dtype="float32")
        self.sola_buffer = torch.zeros(self.sola_buffer_frame, device=self.config.device, dtype=torch.float32)
        self.sola_den_kernel = torch.ones(1, 1, self.sola_buffer_frame, device=self.config.device, dtype=torch.float32)
        self.skip_head = self.extra_frame // self.zc
        self.return_length = (self.block_frame + self.sola_buffer_frame + self.sola_search_frame) // self.zc
        self.fade_in_window = torch.sin(
            0.5 * np.pi * torch.linspace(0.0, 1.0, steps=self.sola_buffer_frame, device=self.config.device)
        ) ** 2
        self.fade_out_window = 1 - self.fade_in_window
        self.resampler = tat.Resample(orig_freq=self.sample_rate, new_freq=16000, dtype=torch.float32).to(self.config.device)
        self.resampler2 = None
        if self.rvc.tgt_sr != self.sample_rate:
            self.resampler2 = tat.Resample(orig_freq=self.rvc.tgt_sr, new_freq=self.sample_rate, dtype=torch.float32).to(self.config.device)
        self.last_pitch = None
        self.last_formant = None
        self.last_index_rate = None

    def _setup_ort_decoder(self, model_path):
        """把 HiFi-GAN 解码器导出为动态 shape ONNX，并用 ONNX Runtime CPU 执行。

        模型首次使用时会导出并缓存到 configs/onnx_cache/<模型名>_dec_v1.onnx；
        之后启动直接复用。设置环境变量 RVC_V2_ORT_DEC=0 可关闭该加速。
        """
        if os.environ.get("RVC_V2_ORT_DEC", "1") == "0":
            return
        import onnxruntime as ort

        dec = self.rvc.net_g.dec
        if not hasattr(dec, "conv_pre") or not hasattr(dec, "cond"):
            return
        torch = self.torch
        C = int(dec.conv_pre.in_channels)
        G = int(dec.cond.in_channels)
        cache_dir = ROOT / "configs" / "onnx_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / (Path(model_path).stem + "_dec_v1.onnx")
        if not cache_path.is_file() or cache_path.stat().st_size < 1000000:
            class _DecWrap(torch.nn.Module):
                def __init__(self, mod):
                    super().__init__()
                    self.mod = mod
                def forward(self, z, f0, g):
                    return self.mod(z, f0, g=g)
            zz = torch.randn(1, C, 30)
            ff = torch.full((1, 30), 220.0)
            gg = torch.randn(1, G, 1)
            tmp = cache_path.with_name(cache_path.name + ".tmp")
            with torch.no_grad():
                torch.onnx.export(
                    _DecWrap(dec).eval(), (zz, ff, gg), str(tmp),
                    input_names=["z", "f0", "g"], output_names=["audio"],
                    opset_version=17, dynamo=False,
                    dynamic_axes={"z": {2: "T"}, "f0": {1: "T"}, "audio": {2: "T_out"}},
                )
            try:
                tmp.replace(cache_path)
            except Exception:
                os.replace(str(tmp), str(cache_path))
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads_hint
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(str(cache_path), sess_options=so, providers=["CPUExecutionProvider"])
        orig = dec

        class _OrtDec(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.orig = orig
                self._sess = sess
                self._active = True
            def forward(self, x, f0, g=None, n_res=None):
                try:
                    # 只有 formant=0（或不做重采样）时 shapes 与原解码器一致，才走 ONNX
                    if self._active and g is not None and (n_res is None or int(n_res) == int(x.shape[-1])):
                        out = self._sess.run(None, {
                            "z": x.detach().cpu().float().numpy(),
                            "f0": f0.detach().cpu().float().numpy(),
                            "g": g.detach().cpu().float().numpy(),
                        })[0]
                        return torch.from_numpy(out).to(x.device, dtype=x.dtype)
                except Exception:
                    self._active = False
                return self.orig(x, f0, g=g, n_res=n_res)

        self.rvc.net_g.dec = _OrtDec()
        self.ort_dec_enabled = True
        print("[v2] ONNX decoder loaded:", cache_path, flush=True)

    def _reset_state(self):
        self.input_wav.zero_()
        self.input_wav_res.zero_()
        self.rms_buffer.fill(0.0)
        self.sola_buffer.zero_()
        if hasattr(self.rvc, "cache_pitch"):
            self.rvc.cache_pitch.zero_()
        if hasattr(self.rvc, "cache_pitchf"):
            self.rvc.cache_pitchf.zero_()
        self.last_pitch = None
        self.last_formant = None
        self.last_index_rate = None

    def prewarm(self):
        """用一段 220Hz 正弦波空跑一遍，触发算子初始化与缓存预热，避免第一块卡顿。"""
        phase = self.torch.arange(self.block_frame, device=self.config.device, dtype=self.torch.float32)
        probe = 0.05 * self.torch.sin(2 * np.pi * 220.0 * phase / self.sample_rate)
        self.process(probe.cpu().numpy(), 12.0, 0.0, 0.0, 0.5, -60.0, 0)
        dev = str(self.config.device)
        if dev.startswith("cuda"):
            try:
                self.torch.cuda.synchronize(self.config.device)
            except Exception:
                pass
        # 预热会污染滑窗状态，跑完清空
        self._reset_state()

    def process(self, audio, pitch, formant, index_rate, rms_mix, threshold, f0_method):
        """处理一个 block，返回同长度的变声块（float32，当前采样率）。"""
        torch = self.torch
        F = self.F
        if len(audio) != self.block_frame:
            raise ValueError("block mismatch: engine=%d request=%d" % (self.block_frame, len(audio)))
        # 实时参数变化时通知 RVC（Pitch/Formant/Index 无需重启引擎）
        if self.last_pitch != pitch:
            self.rvc.change_key(pitch)
            self.last_pitch = pitch
        if self.last_formant != formant:
            self.rvc.change_formant(formant)
            self.last_formant = formant
        if self.last_index_rate != index_rate:
            if index_rate == 0.0 or self.index_path:
                try:
                    self.rvc.change_index_rate(index_rate)
                except Exception:
                    traceback.print_exc()
            self.last_index_rate = index_rate

        # 噪声门：输入电平低于 threshold(dB) 的片段直接静音，避免底噪触发变声
        indata = np.asarray(audio, dtype=np.float32).copy()
        if threshold > -60.0:
            gated = np.append(self.rms_buffer, indata)
            rms = self.librosa.feature.rms(y=gated, frame_length=4 * self.zc, hop_length=self.zc)[:, 2:]
            self.rms_buffer[:] = gated[-4 * self.zc:]
            gated = gated[2 * self.zc - self.zc // 2:]
            below = self.librosa.amplitude_to_db(rms, ref=1.0)[0] < threshold
            for i in range(below.shape[0]):
                if below[i]:
                    gated[i * self.zc:(i + 1) * self.zc] = 0
            indata = gated[self.zc // 2:]

        # 输入滑窗左移一个 block，把新音频放到末尾（保留 CONTEXT 长度的历史）
        self.input_wav[:-self.block_frame] = self.input_wav[self.block_frame:].clone()
        self.input_wav[-self.block_frame:] = torch.from_numpy(indata).to(self.config.device)
        self.input_wav_res[:-self.block_frame_16k] = self.input_wav_res[self.block_frame_16k:].clone()
        # 输入重采样：当前采样率 → 16kHz，供 Hubert / F0 提取使用
        resample_input = self.input_wav[-self.block_frame - 2 * self.zc:]
        resampled = self.run_cuda_graph(
            self.resampler, "v2-input-resample", lambda v: self.resampler(v), resample_input
        )[160:]
        self.input_wav_res[-self.block_frame_16k:] = resampled[-self.block_frame_16k:]

        # F0 提取方法：0=RMVPE(准但慢) 1=FCPE 2=PM(最快)
        method = F0_KEYS[max(0, min(2, int(f0_method)))]
        infer_wav = self.rvc.infer(
            self.input_wav_res, self.block_frame_16k, self.skip_head, self.return_length, method
        )
        # 输出重采样：模型采样率 → 主进程采样率
        if self.resampler2 is not None:
            infer_wav = self.run_cuda_graph(
                self.resampler2, "v2-output-resample", lambda v: self.resampler2(v), infer_wav
            )

        # RMS 包络混合：0=音量完全跟随原声强弱，1=保持模型自身的音量起伏
        if rms_mix < 1.0:
            input_tail = self.input_wav[self.extra_frame:]
            rms1 = self.librosa.feature.rms(
                y=input_tail[: infer_wav.shape[0]].cpu().numpy(), frame_length=4 * self.zc, hop_length=self.zc
            )
            rms1 = torch.from_numpy(rms1).to(self.config.device)
            rms1 = F.interpolate(rms1.unsqueeze(0), size=infer_wav.shape[0] + 1, mode="linear", align_corners=True)[0, 0, :-1]
            rms2 = self.librosa.feature.rms(
                y=infer_wav.cpu().numpy(), frame_length=4 * self.zc, hop_length=self.zc
            )
            rms2 = torch.from_numpy(rms2).to(self.config.device)
            rms2 = F.interpolate(rms2.unsqueeze(0), size=infer_wav.shape[0] + 1, mode="linear", align_corners=True)[0, 0, :-1]
            rms2 = torch.maximum(rms2, torch.full_like(rms2, 1e-3))
            infer_wav *= torch.pow(rms1 / rms2, 1.0 - rms_mix)

        # SOLA：在重叠区做互相关，搜索最佳对齐偏移（最多 40ms 重叠）
        conv_input = infer_wav[None, None, : self.sola_buffer_frame + self.sola_search_frame]
        cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
        cor_den = torch.sqrt(F.conv1d(conv_input ** 2, self.sola_den_kernel) + 1e-8)
        sola_offset = int(torch.argmax(cor_nom[0, 0] / cor_den[0, 0]))
        infer_wav = infer_wav[sola_offset:]
        infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
        infer_wav[: self.sola_buffer_frame] += self.sola_buffer * self.fade_out_window
        # 保存尾部重叠段，供下一块做淡入淡出衔接
        self.sola_buffer[:] = infer_wav[self.block_frame: self.block_frame + self.sola_buffer_frame]
        return infer_wav[: self.block_frame].float().cpu().numpy()


# ---------- 推理子进程入口 ----------
def _inference_worker(cfg, sh):
    """子进程入口：加载模型，循环从输入环取块 → 推理 → 写入输出环。"""
    try:
        # 子进程工作目录切到整合包根目录，保证 import 正确
        root = cfg["rvc_root"]
        os.chdir(root)
        if root not in sys.path:
            sys.path.insert(0, root)
        # 必须在导入 torch 之前设置线程数环境变量，并把进程绑到 P 核
        n = max(1, min(int(cfg.get("threads") or 6), os.cpu_count() or 1, 12))
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[k] = str(n)
        _setup_inference_process()
        # 用队列向主进程汇报“加载中/就绪/错误”
        q = sh["queue"]
        q.put(("status", "正在加载模型..."))
        engine = RVCStreamEngine(cfg)
        q.put(("status", "正在预热模型..."))
        engine.prewarm()
        q.put(("ready", None))

        # 把共享内存映射成 numpy 视图，形状 = [槽位数, 每块帧数]
        slots = SLOTS
        bf = int(cfg["block_frames"])
        in_view = np.frombuffer(sh["in_raw"], dtype=np.float32).reshape(slots, bf)
        out_view = np.frombuffer(sh["out_raw"], dtype=np.float32).reshape(slots, bf)
        stop = sh["stop"]

        # 主循环：有输入块就处理；暂时没有就小睡 1ms，避免空转吃满 CPU
        while not stop.is_set():
            iw = int(sh["in_write"].value)
            ir = int(sh["in_read"].value)
            if iw <= ir:
                time.sleep(0.001)
                continue
            slot = ir % slots
            block = in_view[slot].copy()
            sh["in_read"].value = ir + 1

            # 每次都从共享原子变量重新读取参数，界面滑杆拖动立即生效
            pitch = float(sh["pitch"].value)
            formant = float(sh["formant"].value)
            index_rate = float(sh["index_rate"].value)
            rms_mix = float(sh["rms_mix"].value)
            gate = float(sh["gate"].value)
            f0i = int(sh["f0"].value)
            out_gain = float(sh["out_gain"].value)

            # 计时并调用引擎处理；异常通过队列发给主进程弹窗
            t0 = time.perf_counter()
            try:
                out = engine.process(block, pitch, formant, index_rate, rms_mix, gate, f0i)
            except Exception:
                q.put(("error", traceback.format_exc()))
                break
            if out_gain != 0.0:
                out = out * np.float32(10.0 ** (out_gain / 20.0))
            sh["infer_ms"].value = (time.perf_counter() - t0) * 1000.0

            # 写回输出环；输出环已满说明下游没取走，丢弃本块并计入掉块
            ow = int(sh["out_write"].value)
            orr = int(sh["out_read"].value)
            if ow - orr >= slots:
                sh["out_drops"].value += 1
                continue
            out_view[ow % slots] = out[:bf]
            sh["out_write"].value = ow + 1
        q.put(("status", "stopped"))
    except Exception:
        try:
            sh["queue"].put(("error", traceback.format_exc()))
        except Exception:
            pass


class RealtimeApp:
    """主界面与音频回调逻辑（运行在音频 I/O 进程）。"""

    def __init__(self, root):
        # 创建 Tk 变量与控件，读取上次保存的配置
        import tkinter as tk
        from tkinter import ttk
        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.cfg = load_cfg()
        self.in_stream = None
        self.out_stream = None
        self.sh = None
        self.proc = None
        self.block_frames = 0
        self.sr = 48000
        self._in_view = None
        self._out_view = None
        self.audio_thread_ready = False
        self._loading = False
        self._models = {}
        self._indexes = {}
        self._in_devs = []
        self._out_devs = []
        self._build_ui()
        self._fill_models()
        self.refresh_devices()
        self._apply_cfg_to_ui()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(250, self._poll)

    def _build_ui(self):
        tk = self.tk
        ttk = self.ttk
        r = self.root
        r.title("RVC Realtime v2")
        r.minsize(760, 720)

        self.model_var = tk.StringVar()
        self.index_var = tk.StringVar(value=NO_INDEX)
        self.in_var = tk.StringVar()
        self.out_var = tk.StringVar()
        self.sr_var = tk.StringVar(value=str(self.cfg["sample_rate"]))
        self.block_var = tk.IntVar(value=int(self.cfg["block_ms"]))
        self.cross_var = tk.IntVar(value=int(self.cfg["crossfade_ms"]))
        self.ctx_var = tk.IntVar(value=int(self.cfg["context_ms"]))
        self.f0_var = tk.StringVar(value=str(self.cfg["f0_method"]))
        self.excl_var = tk.BooleanVar(value=bool(self.cfg["wasapi_exclusive"]))
        self.threads_var = tk.StringVar(value=str(self.cfg.get("threads", 6)))
        self.pitch_var = tk.DoubleVar(value=float(self.cfg["pitch"]))
        self.formant_var = tk.DoubleVar(value=float(self.cfg["formant"]))
        self.index_rate_var = tk.DoubleVar(value=float(self.cfg["index_rate"]))
        self.rms_var = tk.DoubleVar(value=float(self.cfg["rms_mix"]))
        self.gate_var = tk.DoubleVar(value=float(self.cfg["gate_db"]))
        self.out_db_var = tk.DoubleVar(value=float(self.cfg["output_db"]))
        self.status_var = tk.StringVar(value="未启动")

        # ---- 模型与索引选择区（模型决定音色，索引可选）----
        frm = ttk.LabelFrame(r, text="模型与索引", padding=6)
        frm.pack(fill="x", padx=8, pady=4)
        ttk.Label(frm, text="MODEL").grid(row=0, column=0, sticky="w")
        self.model_combo = ttk.Combobox(frm, textvariable=self.model_var, width=64)
        self.model_combo.grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(frm, text="浏览", command=self._browse_model).grid(row=0, column=2)
        ttk.Label(frm, text="INDEX").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.index_combo = ttk.Combobox(frm, textvariable=self.index_var, width=64)
        self.index_combo.grid(row=1, column=1, sticky="we", padx=4, pady=(4, 0))
        ttk.Button(frm, text="浏览", command=self._browse_index).grid(row=1, column=2, pady=(4, 0))
        frm.columnconfigure(1, weight=1)

        # ---- 音频设备区：输入选麦克风；输出可选耳机或虚拟声卡（供 OBS/聊天软件用）----
        dev = ttk.LabelFrame(r, text="音频设备", padding=6)
        dev.pack(fill="x", padx=8, pady=4)
        ttk.Label(dev, text="输入").grid(row=0, column=0, sticky="w")
        self.in_combo = ttk.Combobox(dev, textvariable=self.in_var, width=52)
        self.in_combo.grid(row=0, column=1, sticky="we", padx=4)
        ttk.Label(dev, text="输出").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.out_combo = ttk.Combobox(dev, textvariable=self.out_var, width=52)
        self.out_combo.grid(row=1, column=1, sticky="we", padx=4, pady=(4, 0))
        ttk.Button(dev, text="刷新设备", command=self.refresh_devices).grid(row=0, column=2, rowspan=2, padx=4)
        dev.columnconfigure(1, weight=1)

        # ---- 音频分块设置区：这几项改了要重启推理进程，点“启动/重载引擎”时生效 ----
        opt = ttk.LabelFrame(r, text="音频设置（改 BLOCK / CROSSFADE / CONTEXT 后需重启）", padding=6)
        opt.pack(fill="x", padx=8, pady=4)
        ttk.Label(opt, text="采样率").grid(row=0, column=0, sticky="w")
        self.sr_combo = ttk.Combobox(opt, textvariable=self.sr_var, values=("44100", "48000", "96000"), width=8, state="readonly")
        self.sr_combo.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(opt, text="F0").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.f0_combo = ttk.Combobox(opt, textvariable=self.f0_var, values=F0_NAMES, width=8, state="readonly")
        self.f0_combo.grid(row=0, column=3, sticky="w", padx=4)
        ttk.Label(opt, text="线程").grid(row=0, column=4, sticky="w", padx=(12, 0))
        self.thread_spin = ttk.Spinbox(opt, from_=1, to=16, textvariable=self.threads_var, width=4)
        self.thread_spin.grid(row=0, column=5, sticky="w", padx=4)
        ttk.Checkbutton(opt, text="WASAPI 独占", variable=self.excl_var).grid(row=0, column=6, sticky="w", padx=(12, 0))

        ttk.Label(opt, text="BLOCK ms").grid(row=1, column=0, sticky="w", padx=(4, 0))
        tk.Scale(opt, variable=self.block_var, from_=20, to=1000, resolution=1, orient="horizontal", length=190).grid(row=1, column=1, sticky="we", padx=4)
        ttk.Label(opt, text="CROSSFADE ms").grid(row=1, column=2, sticky="w", padx=(12, 0))
        tk.Scale(opt, variable=self.cross_var, from_=10, to=100, resolution=1, orient="horizontal", length=190).grid(row=1, column=3, sticky="we", padx=4)
        ttk.Label(opt, text="CONTEXT ms").grid(row=1, column=4, sticky="w", padx=(12, 0))
        tk.Scale(opt, variable=self.ctx_var, from_=0, to=3000, resolution=50, orient="horizontal", length=190).grid(row=1, column=5, columnspan=2, sticky="we", padx=4)

        # ---- 实时参数区：拖动滑杆会直接写共享内存，不用重启 ----
        prm = ttk.LabelFrame(r, text="实时参数（拖动立即生效）", padding=6)
        prm.pack(fill="x", padx=8, pady=4)

        def scale_row(parent, row, col, label, var, f, t, res):
            ttk.Label(parent, text=label).grid(row=row, column=col * 2, sticky="w", padx=(4, 0), pady=2)
            return tk.Scale(parent, variable=var, from_=f, to=t, resolution=res, orient="horizontal", showvalue=True, length=210).grid(row=row, column=col * 2 + 1, sticky="we", padx=4, pady=2)

        scale_row(prm, 0, 0, "PITCH", self.pitch_var, -24, 24, 1)
        scale_row(prm, 0, 1, "FORMANT", self.formant_var, -12, 12, 0.1)
        scale_row(prm, 1, 0, "INDEX", self.index_rate_var, 0, 1, 0.01)
        scale_row(prm, 1, 1, "RMS MIX", self.rms_var, 0, 1, 0.01)
        scale_row(prm, 2, 0, "GATE dB", self.gate_var, -60, 0, 1)
        scale_row(prm, 2, 1, "OUTPUT dB", self.out_db_var, -18, 12, 0.5)
        # 任一实时参数变化就写一次共享变量
        for var in (self.pitch_var, self.formant_var, self.index_rate_var, self.rms_var, self.gate_var, self.out_db_var, self.f0_var):
            var.trace_add("write", lambda *_: self._push_live_params())

        # ---- 启停按钮与状态显示 ----
        btns = ttk.Frame(r)
        btns.pack(fill="x", padx=8, pady=6)
        self.start_btn = ttk.Button(btns, text="▶ 启动 / 重载引擎", command=self.on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(btns, text="■ 停止", command=self.on_stop)
        self.stop_btn.pack(side="left", padx=6)
        ttk.Label(r, textvariable=self.status_var, anchor="w", justify="left", wraplength=730).pack(fill="x", padx=10, pady=(2, 6))
        ttk.Label(r, text="提示: 实时监听请戴耳机；要输出给其他软件，把输出设备选成虚拟声卡(VB-Cable 等)的输入。", wraplength=730, justify="left").pack(fill="x", padx=10, pady=(0, 8))

    def _fill_models(self):
        """扫描模型与索引并填充下拉框。"""
        self._models = {}
        names = []
        for p in scan_models():
            key = p.name
            if key in self._models:
                key = str(p.relative_to(ROOT / "assets" / "weights"))
            self._models[key] = str(p)
            names.append(key)
        self.model_combo["values"] = names
        self._indexes = {}
        self.index_combo["values"] = [NO_INDEX] + self._fill_index_values()
        if names and not self.model_var.get():
            self.model_var.set(names[0])

    def _fill_index_values(self):
        """收集 logs 目录下的索引并填充 index_combo。"""
        vals = []
        for p in scan_indexes():
            key = p.name
            if key in self._indexes:
                key = str(p.relative_to(ROOT / "logs"))
            self._indexes[key] = str(p)
            vals.append(key)
        return vals

    def _browse_model(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="选择 RVC 模型", initialdir=str(ROOT / "assets" / "weights"), filetypes=[("RVC model", "*.pth"), ("All", "*.*")])
        if p:
            self._models[Path(p).name] = p
            vals = list(self.model_combo["values"])
            if Path(p).name not in vals:
                vals.append(Path(p).name)
            self.model_combo["values"] = vals
            self.model_var.set(Path(p).name)

    def _browse_index(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="选择 index（可选）", initialdir=str(ROOT / "logs"), filetypes=[("RVC index", "*.index"), ("All", "*.*")])
        if p:
            self._indexes[Path(p).name] = p
            vals = list(self.index_combo["values"])
            if Path(p).name not in vals:
                vals.append(Path(p).name)
            self.index_combo["values"] = vals
            self.index_var.set(Path(p).name)

    def refresh_devices(self):
        """刷新设备列表：只列出具备对应输入/输出通道的设备。"""
        try:
            devs = sd.query_devices()
            apis = sd.query_hostapis()
        except Exception as e:
            self._in_devs = []
            self._out_devs = []
            self.status_var.set("枚举音频设备失败: %s" % e)
            return

        def label(i, d):
            try:
                api = apis[d["hostapi"]]["name"]
            except Exception:
                api = "?"
            return "%d: %s [%s]" % (i, d.get("name", "?"), api)

        self._in_devs = [(i, label(i, d)) for i, d in enumerate(devs) if d.get("max_input_channels", 0) > 0]
        self._out_devs = [(i, label(i, d)) for i, d in enumerate(devs) if d.get("max_output_channels", 0) > 0]
        self.in_combo["values"] = [l for _, l in self._in_devs]
        self.out_combo["values"] = [l for _, l in self._out_devs]
        self._default_for(self.in_var, self._in_devs, 0)
        self._default_for(self.out_var, self._out_devs, 1)

    def _default_for(self, var, devs, idx):
        """当组合框为空时，使用系统默认设备或列表第一项。"""
        if var.get() or not devs:
            return
        try:
            di = sd.default.device[idx]
            found = next((l for i, l in devs if i == di), None)
            var.set(found or devs[0][1])
        except Exception:
            var.set(devs[0][1])

    def _apply_cfg_to_ui(self):
        """把配置文件里的选择回填到界面控件。"""
        cfg = self.cfg
        m = cfg.get("model") or ""
        if m in self._models:
            self.model_var.set(m)
        else:
            base = Path(m).name if m else ""
            if base in self._models:
                self.model_var.set(base)
            elif base:
                self._models[base] = m
                vals = list(self.model_combo["values"])
                vals.append(base)
                self.model_combo["values"] = vals
                self.model_var.set(base)
        idx = cfg.get("index") or NO_INDEX
        if idx != NO_INDEX:
            if idx not in self._indexes:
                base = Path(idx).name
                if base in self._indexes:
                    idx = base
            self.index_var.set(idx if idx in self._indexes else NO_INDEX)
        for var, key, seq in ((self.in_var, "input_device", [l for _, l in self._in_devs]), (self.out_var, "output_device", [l for _, l in self._out_devs])):
            name = cfg.get(key) or ""
            if name in seq:
                var.set(name)
            else:
                hit = next((l for l in seq if name and name.split(": ", 1)[-1].lower() in l.lower()), None)
                var.set(hit or (self.in_var.get() if var is self.in_var else self.out_var.get()))
        sr = str(cfg.get("sample_rate", 48000))
        if sr in ("44100", "48000", "96000"):
            self.sr_var.set(sr)
        if str(cfg.get("f0_method", "PM")) in F0_NAMES:
            self.f0_var.set(str(cfg.get("f0_method")))
        self.threads_var.set(str(cfg.get("threads", 6)))

    def _selected_device(self, devs, label):
        """根据下拉框显示文本找回设备索引。"""
        for i, l in devs:
            if l == label:
                return i
        return None

    def _push_live_params(self):
        """把界面上的实时参数写入共享内存，推理进程下一块就会读到。"""
        sh = self.sh
        if sh is None:
            return
        try:
            sh["pitch"].value = float(self.pitch_var.get())
            sh["formant"].value = float(self.formant_var.get())
            sh["index_rate"].value = float(self.index_rate_var.get())
            sh["rms_mix"].value = float(self.rms_var.get())
            sh["gate"].value = float(self.gate_var.get())
            sh["out_gain"].value = float(self.out_db_var.get())
            sh["f0"].value = F0_NAMES.index(self.f0_var.get())
        except Exception:
            pass

    def _collect_cfg(self):
        """收集界面当前所有设置，供启动引擎与保存配置使用。"""
        model_key = self.model_var.get()
        model_path = self._models.get(model_key, model_key)
        index_key = self.index_var.get()
        index_path = ""
        if index_key and index_key != NO_INDEX:
            index_path = self._indexes.get(index_key) or (index_key if Path(index_key).is_file() else "")
        in_idx = self._selected_device(self._in_devs, self.in_var.get())
        out_idx = self._selected_device(self._out_devs, self.out_var.get())
        try:
            sr = int(self.sr_var.get())
        except Exception:
            sr = 48000
        try:
            block_ms = int(float(self.block_var.get()))
            cross_ms = int(float(self.cross_var.get()))
            ctx_ms = int(float(self.ctx_var.get()))
            threads = int(float(self.threads_var.get()))
        except Exception:
            block_ms, cross_ms, ctx_ms, threads = 130, 40, 1200, 6
        return {
            "model": model_key, "model_path": model_path, "index": index_key if index_key != NO_INDEX else NO_INDEX,
            "index_path": index_path, "in_idx": in_idx, "out_idx": out_idx, "sr": sr,
            "block_ms": max(20, block_ms), "crossfade_ms": max(10, min(100, cross_ms)),
            "context_ms": max(200, min(3000, ctx_ms)), "f0_method": self.f0_var.get(),
            "wasapi_exclusive": bool(self.excl_var.get()), "threads": max(1, min(16, threads)),
        }

    def _save_ui_cfg(self, c):
        """把当前界面状态持久化到配置文件。"""
        self.cfg.update({
            "model": c["model"], "index": c["index"], "input_device": self.in_var.get(),
            "output_device": self.out_var.get(), "sample_rate": c["sr"], "block_ms": c["block_ms"],
            "crossfade_ms": c["crossfade_ms"], "context_ms": c["context_ms"], "f0_method": c["f0_method"],
            "wasapi_exclusive": c["wasapi_exclusive"], "threads": c["threads"],
            "pitch": float(self.pitch_var.get()), "formant": float(self.formant_var.get()),
            "index_rate": float(self.index_rate_var.get()), "rms_mix": float(self.rms_var.get()),
            "gate_db": float(self.gate_var.get()), "output_db": float(self.out_db_var.get()),
        })
        save_cfg(self.cfg)

    def on_start(self):
        """启动/重载：校验输入 → 创建共享内存 → 拉起推理子进程 → 等加载完成 → 打开音频流。"""
        from tkinter import messagebox
        if self._loading:
            return
        self.on_stop(silent=True)
        c = self._collect_cfg()
        if not c["model_path"] or not Path(c["model_path"]).is_file():
            messagebox.showerror("缺少模型", "请先选择有效的 .pth 模型文件")
            return
        if c["in_idx"] is None or c["out_idx"] is None:
            messagebox.showerror("缺少设备", "请选择有效的输入和输出音频设备")
            return
        if c["index_path"] and not Path(c["index_path"]).is_file():
            c["index_path"] = ""
        if not c["index_path"]:
            self.index_rate_var.set(0.0)

        # 先探测输入/输出设备都支持的采样率与通道数
        # （VoiceMeeter 等虚拟声卡常用 44100/48000，采样率不匹配会报 -9985 Device unavailable）
        devs = sd.query_devices()
        apis = sd.query_hostapis()
        try:
            in_api = apis[devs[c["in_idx"]]["hostapi"]].get("name", "")
            out_api = apis[devs[c["out_idx"]]["hostapi"]].get("name", "")
        except Exception:
            in_api = out_api = ""
        sr, in_ch, out_ch = self._pick_stream_format(c["in_idx"], c["out_idx"], c["sr"], devs[c["in_idx"]], devs[c["out_idx"]])
        if sr != c["sr"]:
            self.status_var.set("所选采样率不可用，已自动改为 %d Hz" % sr)
        # 把 block_ms 对齐到整帧（zc = 10ms 帧数），与引擎侧的计算方式保持一致
        zc = max(1, sr // 100)
        bf = max(zc, int(round(c["block_ms"] / 1000.0 * sr / zc) * zc))

        # 创建跨进程共享对象：环形缓冲、四个读写计数、统计量、实时参数、停止事件
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        sh = {
            "queue": q,
            "in_raw": ctx.RawArray(ctypes.c_float, SLOTS * bf),
            "out_raw": ctx.RawArray(ctypes.c_float, SLOTS * bf),
            "in_write": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "in_read": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "out_write": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "out_read": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "in_drops": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "out_drops": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "underruns": ctx.Value(ctypes.c_uint64, 0, lock=False),
            "infer_ms": ctx.Value(ctypes.c_double, 0.0, lock=False),
            "stop": ctx.Event(),
        }
        for name in ("pitch", "formant", "index_rate", "rms_mix", "gate", "out_gain"):
            sh[name] = ctx.Value(ctypes.c_double, float(getattr(self, {"pitch": "pitch_var", "formant": "formant_var", "index_rate": "index_rate_var", "rms_mix": "rms_var", "gate": "gate_var", "out_gain": "out_db_var"}[name]).get()), lock=False)
        sh["f0"] = ctx.Value(ctypes.c_int, F0_NAMES.index(self.f0_var.get()), lock=False)

        # 传给推理子进程的启动配置
        ecfg = {
            "rvc_root": str(ROOT), "model_path": c["model_path"], "index_path": c["index_path"],
            "sample_rate": sr, "block_ms": c["block_ms"], "crossfade_ms": c["crossfade_ms"],
            "context_ms": c["context_ms"], "block_frames": bf, "threads": c["threads"],
            "pitch": float(self.pitch_var.get()), "formant": float(self.formant_var.get()),
            "index_rate": float(self.index_rate_var.get()),
        }

        self._loading = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="disabled")
        self.status_var.set("正在启动推理进程...")
        proc = ctx.Process(target=_inference_worker, args=(ecfg, sh), daemon=True)
        try:
            proc.start()
            self.proc = proc
            self.sh = sh
            self.block_frames = bf
            self.sr = sr
            self._in_view = np.frombuffer(sh["in_raw"], dtype=np.float32).reshape(SLOTS, bf)
            self._out_view = np.frombuffer(sh["out_raw"], dtype=np.float32).reshape(SLOTS, bf)
            self._drain_start_messages(q, proc)
        except Exception:
            messagebox.showerror("启动失败", traceback.format_exc()[-1500:])
            self.on_stop(silent=True)
        finally:
            self._loading = False
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="normal")
        if self.sh is None or self.proc is None:
            return

        # 打开音频流：勾选了 WASAPI 独占就先尝试独占，失败自动回落到共享模式
        extra = None
        if c["wasapi_exclusive"] and ("WASAPI" in in_api or "WASAPI" in out_api):
            try:
                extra = sd.WasapiSettings(exclusive=True)
            except Exception:
                extra = None
        opened = False
        first_err = None
        if extra is not None:
            try:
                self._open_stream(c, in_ch, out_ch, extra)
                opened = True
            except Exception as e:
                first_err = e
                extra = None
        if not opened:
            try:
                self._open_stream(c, in_ch, out_ch, None)
                opened = True
                if first_err is not None:
                    self.status_var.set("WASAPI 独占不可用，已改用共享模式: %s" % str(first_err)[:80])
            except Exception as e:
                first_err = e
        if not opened:
            # VoiceMeeter 的 WASAPI 输入/输出端点常常采样率不一致（如 44100 vs 48000）。
            # 自动换用同名设备的 MME/DirectSound 端点（系统会重采样），保持当前采样率不变。
            in_alts = self._find_alt_devices(c["in_idx"], True)
            out_alts = self._find_alt_devices(c["out_idx"], False)
            for ai in in_alts:
                for ao in out_alts:
                    try:
                        sd.check_input_settings(device=ai, channels=in_ch, dtype="float32", samplerate=sr)
                        sd.check_output_settings(device=ao, channels=out_ch, dtype="float32", samplerate=sr)
                    except Exception:
                        continue
                    c2 = dict(c)
                    c2["in_idx"] = ai
                    c2["out_idx"] = ao
                    try:
                        self._open_stream(c2, in_ch, out_ch, None)
                        c = c2
                        opened = True
                        self.status_var.set("设备采样率不一致，已自动改用 MME/DirectSound 端点")
                        break
                    except Exception as e:
                        first_err = e
                if opened:
                    break
        if not opened:
            messagebox.showerror("打开音频流失败", (str(first_err)[-1200:] + "\n\n提示：Voicemeeter 请把 Windows 声音设置里 VoiceMeeter Input 与 VoiceMeeter Output 的采样率设为一致（如 48000 Hz），或直接选择带 [MME]/[DirectSound] 的同名设备。"))
            self.on_stop(silent=True)
            return
        self._save_ui_cfg(c)
        self._push_live_params()
        self.status_var.set("运行中")

    def _drain_start_messages(self, q, proc):
        """等待子进程加载完成；轮询队列里的状态，出错/超时则抛异常。"""
        deadline = time.time() + 600.0
        while time.time() < deadline:
            if not proc.is_alive():
                try:
                    kind, msg = q.get_nowait()
                except Exception:
                    raise RuntimeError("推理进程意外退出（exitcode=%s）" % proc.exitcode)
                if kind == "error":
                    raise RuntimeError(msg)
                raise RuntimeError("推理进程已退出")
            try:
                kind, msg = q.get(timeout=0.05)
            except queue.Empty:
                self.root.update_idletasks()
                continue
            if kind == "status":
                self.status_var.set(str(msg))
                self.root.update_idletasks()
            elif kind == "ready":
                return
            elif kind == "error":
                raise RuntimeError(msg)
        raise RuntimeError("加载超时")

    def _pick_stream_format(self, in_idx, out_idx, want_sr, in_dev, out_dev):
        """挑选输入/输出设备都支持的采样率与通道数，优先用户选择。"""
        max_in = max(1, int(in_dev.get("max_input_channels", 1)))
        max_out = max(1, int(out_dev.get("max_output_channels", 1)))
        rates = []
        for r in (int(want_sr), int(round(float(in_dev.get("default_samplerate", want_sr) or want_sr))),
                  int(round(float(out_dev.get("default_samplerate", want_sr) or want_sr))), 48000, 44100):
            if r > 0 and r not in rates:
                rates.append(r)
        ch_in = [v for v in (2, 1) if v <= max_in]
        ch_out = [v for v in (2, 1) if v <= max_out]
        for sr in rates:
            for ci in ch_in:
                for co in ch_out:
                    try:
                        sd.check_input_settings(device=in_idx, channels=ci, dtype="float32", samplerate=sr)
                        sd.check_output_settings(device=out_idx, channels=co, dtype="float32", samplerate=sr)
                        return sr, ci, co
                    except Exception:
                        continue
        return int(want_sr), min(2, max_in), min(2, max_out)

    def _device_api_name(self, dev_idx):
        try:
            d = sd.query_devices(dev_idx)
            return str(sd.query_hostapis()[d["hostapi"]].get("name", ""))
        except Exception:
            return ""

    def _find_alt_devices(self, dev_idx, need_input):
        """找同名设备的非 WASAPI 端点（MME/DirectSound，内部可重采样），用于采样率冲突时回退。"""
        try:
            devs = sd.query_devices()
            apis = sd.query_hostapis()
        except Exception:
            return []
        try:
            name = devs[dev_idx].get("name", "")
        except Exception:
            return []
        alts = []
        for i, d in enumerate(devs):
            if i == dev_idx or d.get("name", "") != name:
                continue
            if need_input and int(d.get("max_input_channels", 0)) <= 0:
                continue
            if (not need_input) and int(d.get("max_output_channels", 0)) <= 0:
                continue
            try:
                api = str(apis[d["hostapi"]].get("name", ""))
            except Exception:
                api = ""
            if "WASAPI" in api:
                continue
            alts.append(i)
        return alts

    def _close_streams(self):
        for name in ("in_stream", "out_stream"):
            st = getattr(self, name, None)
            setattr(self, name, None)
            if st is not None:
                try:
                    st.abort()
                except Exception:
                    pass
                try:
                    st.close()
                except Exception:
                    pass

    def _open_stream(self, c, in_ch, out_ch, extra):
        """分开打开输入流和输出流：兼容 VoiceMeeter、不同宿主 API/不同设备，避免双工 -9985。"""
        self._close_streams()
        in_extra = extra if (extra is not None and "WASAPI" in self._device_api_name(c["in_idx"])) else None
        out_extra = extra if (extra is not None and "WASAPI" in self._device_api_name(c["out_idx"])) else None
        self.in_stream = sd.InputStream(
            device=c["in_idx"], samplerate=self.sr, blocksize=self.block_frames,
            dtype="float32", channels=in_ch, callback=self._in_callback, extra_settings=in_extra,
        )
        try:
            self.out_stream = sd.OutputStream(
                device=c["out_idx"], samplerate=self.sr, blocksize=self.block_frames,
                dtype="float32", channels=out_ch, callback=self._out_callback, extra_settings=out_extra,
            )
            self.in_stream.start()
            self.out_stream.start()
        except Exception:
            self._close_streams()
            raise

    def on_stop(self, silent=False):
        """停止音频流并结束推理子进程，释放共享内存对象。"""
        self._close_streams()
        sh = self.sh
        if sh is not None:
            try:
                sh["stop"].set()
            except Exception:
                pass
        proc = self.proc
        if proc is not None:
            try:
                proc.join(timeout=3.0)
            except Exception:
                pass
            if proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=2.0)
                except Exception:
                    pass
        self.proc = None
        self.sh = None
        self._in_view = None
        self._out_view = None
        self.audio_thread_ready = False
        if not silent:
            self.status_var.set("已停止")

    def _in_callback(self, indata, frames, time_info, status):
        """输入流回调（音频线程）：只把麦克风块拷贝进输入环，不做重活。"""
        sh = self.sh
        if sh is None:
            return
        if not self.audio_thread_ready:
            self.audio_thread_ready = True
            _audio_thread_realtime()
        bf = self.block_frames
        slots = SLOTS
        n = min(frames, bf)
        try:
            # 输入：把当前麦克风块放入输入环（取第 1 通道，单声道）
            iw = int(sh["in_write"].value)
            ir = int(sh["in_read"].value)
            if iw - ir >= slots:
                sh["in_drops"].value += 1
            else:
                slot = iw % slots
                if n == bf:
                    self._in_view[slot][:] = indata[:, 0]
                else:
                    self._in_view[slot][:n] = indata[:n, 0]
                    self._in_view[slot][n:] = 0.0
                sh["in_write"].value = iw + 1
        except Exception:
            pass

    def _out_callback(self, outdata, frames, time_info, status):
        """输出流回调（音频线程）：从输出环取一块，没有就输出静音并累计欠载。"""
        sh = self.sh
        if sh is None:
            outdata.fill(0.0)
            return
        if not self.audio_thread_ready:
            self.audio_thread_ready = True
            _audio_thread_realtime()
        bf = self.block_frames
        slots = SLOTS
        try:
            ow = int(sh["out_write"].value)
            orr = int(sh["out_read"].value)
            if ow > orr:
                slot = orr % slots
                if frames <= bf:
                    outdata[:frames, :] = self._out_view[slot][:frames][:, None]
                else:
                    outdata[:bf, :] = self._out_view[slot][:, None]
                    outdata[bf:, :] = 0.0
                sh["out_read"].value = orr + 1
            else:
                outdata.fill(0.0)
                sh["underruns"].value += 1
        except Exception:
            outdata.fill(0.0)

    def _poll(self):
        """界面定时轮询：刷新队列消息、推理耗时、掉块/欠载与延迟估算。"""
        sh = self.sh
        if sh is not None and not self._loading:
            try:
                while True:
                    kind, msg = sh["queue"].get_nowait()
                    if kind == "error":
                        self.status_var.set("推理错误: %s" % str(msg)[-300:])
                        from tkinter import messagebox
                        messagebox.showerror("推理进程错误", str(msg)[-2000:])
                        self.on_stop(silent=True)
                        break
                    elif kind == "status":
                        self.status_var.set(str(msg))
            except queue.Empty:
                pass
            except Exception:
                pass
            # 从共享原子变量读取统计信息并刷新状态栏
            sh2 = self.sh
            if sh2 is not None:
                try:
                    ms = float(sh2["infer_ms"].value)
                    drops = int(sh2["in_drops"].value) + int(sh2["out_drops"].value)
                    under = int(sh2["underruns"].value)
                    lat = 2.0 * self.block_frames * 1000.0 / max(1, self.sr)
                    dev_lat = 0.0
                    try:
                        for st in (getattr(self, "in_stream", None), getattr(self, "out_stream", None)):
                            if st is None:
                                continue
                            latv = st.latency
                            if isinstance(latv, (tuple, list)):
                                dev_lat += sum(max(0.0, float(x or 0.0)) for x in latv) * 1000.0
                            else:
                                dev_lat += max(0.0, float(latv or 0.0)) * 1000.0
                    except Exception:
                        pass
                    self.status_var.set("运行中 | 推理 %.1f ms | 掉块 %d / 欠载 %d | 算法延迟≈%.0f ms + 驱动≈%.0f ms" % (ms, drops, under, lat, dev_lat))
                except Exception:
                    pass
        self.root.after(250, self._poll)

    def on_close(self):
        """关闭窗口时先停流、停子进程，再销毁窗口。"""
        try:
            self.on_stop(silent=True)
        finally:
            try:
                self.root.destroy()
            except Exception:
                pass


def main():
    """程序入口：设置界面进程优先级，创建 Tk 主窗口。"""
    mp.freeze_support()
    _set_process_priority(high=False)
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception:
        traceback.print_exc()
        return 1
    RealtimeApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
