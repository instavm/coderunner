"""Detect memory, accelerator and bandwidth so models can be sized to the host.

The memory budget follows llmfit/Jan/whichllm: on Apple silicon the GPU may
wire at most `iogpu.wired_limit_mb` (about 75% of RAM by default) and the
sandbox VM, macOS and the owner's apps need the rest. All sizes are GiB.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import re
import shutil
import subprocess
from typing import Callable

GiB = 1024 ** 3

# Unified-memory bandwidth in GB/s. Ultra chips are two Max dies.
APPLE_BANDWIDTH = {
    "M1": 68, "M1 Pro": 200, "M1 Max": 400, "M1 Ultra": 800,
    "M2": 100, "M2 Pro": 200, "M2 Max": 400, "M2 Ultra": 800,
    "M3": 100, "M3 Pro": 150, "M3 Max": 400, "M3 Ultra": 819,
    "M4": 120, "M4 Pro": 273, "M4 Max": 546,
    "M5": 153,
}
# Binned Max chips (fewer GPU cores, narrower bus) only ship with 36 GB.
BINNED_MAX = {"M3 Max": 300, "M4 Max": 410}
TIER_SCALE = {"": 1, "Pro": 2, "Max": 4, "Ultra": 8}
# Matched in order, so more specific names come first.
NVIDIA_BANDWIDTH = {
    "GB10": 273, "Thor": 273, "GB200": 8000, "B300": 8000, "B200": 8000, "H200": 4800, "GH200": 4000,
    "H100 PCIe": 2000, "H100": 3350, "H800": 3350, "A100-SXM4-80GB": 2039, "A100 80GB": 1935, "A100": 1555,
    "RTX PRO 6000": 1792, "RTX 6000 Ada": 960, "L40S": 864, "L40": 864, "L4": 300, "A6000": 768, "A5000": 768,
    "5090": 1792, "5080": 960, "5070 Ti": 896, "5070": 672, "5060 Ti": 448, "5060": 448,
    "4090": 1008, "4080": 717, "4070 Ti": 504, "4070": 504, "4060 Ti": 288, "4060": 272,
    "3090": 936, "3080": 760, "3070": 448, "3060": 360,
}
# NVIDIA systems whose GPU shares the system's memory (nvidia-smi reports no dedicated VRAM).
NVIDIA_UNIFIED = ("GB10", "Thor", "Orin")
# Which of llama.cpp's builds (runtimes.LLAMA_GPU) serves a Linux PC's NVIDIA card (llama_build):
#  x64: the CUDA 12.8 build, which needs a driver of 570.26 or later ("CUDA 12.8 GA >=570.26", Table 4 of NVIDIA's
#    CUDA Toolkit release notes); an older driver cannot run it, and its PTX for older GPUs cannot be compiled either.
#  arm64 (DGX Spark / GB10, Jetson, Grace): the CUDA 13.5 build. A driver of the R580 branch runs it under CUDA's minor
#    version compatibility ("Existing CUDA 13.x applications run on drivers >=580", Table 3 of the 13.5 release notes)
#    on a card the build has kernels for (CUDA135_KERNELS); anything else needs its PTX compiled by the driver, which
#    takes the driver of CUDA 13.5 itself ("CUDA 13.5 | R620", same notes).
#  Elsewhere, an older driver: the Vulkan build, which uses the driver's own Vulkan and needs no CUDA libraries.
#    ggml-vulkan refuses anything older than Vulkan 1.2 ("Vulkan 1.2 required", ggml-vulkan.cpp, b12776), which
#    NVIDIA's Linux drivers have from 440.48.02 (developer.nvidia.com/vulkan-driver: "Vulkan 1.2 passing
#    vulkan-cts-1.2.1.0 conformance"). Below that the card gets no local model (no_local: "old_driver").
CUDA_FOR_LLAMA = 12.8
CUDA13_DRIVER = 580.0
CUDA135_DRIVER = 620.0
# Compute capabilities the CUDA 13.5 build has kernels for (86-real 89-real 103-real 120a-real 121a-real in
# ggml/src/ggml-cuda/CMakeLists.txt at b12776; the rest is PTX for 7.5, 8.0 and 9.0).
CUDA135_KERNELS = (8.6, 8.9, 10.3, 12.0, 12.1)
VULKAN_DRIVER = 440.48
CUDA_DRIVERS = ((620.0, 13.5), (580.0, 13.0), (570.26, 12.8), (525.60, 12.0), (0.0, 11.0))   # driver -> newest CUDA
# llama.cpp's Vulkan build against its CUDA build on the same NVIDIA card, (writing, reading): pairs from llama.cpp's
# "Performance of llama.cpp with Vulkan" discussion (github.com/ggml-org/llama.cpp/discussions/10879, 2025-2026, Llama
# 7B Q4_0, the same card and comment). Turing and newer write at 0.91-0.98 of CUDA's speed (RTX 3060, 3070, A4000,
# 4050 Laptop, 5070 Ti) and read prompts at 0.71-0.90 (prompt reading uses CUDA's tensor cores better); Pascal and
# Maxwell write as fast (GTX 1070 Ti: 1.20) but read at about 0.42, with no fast integer or half-precision path.
VULKAN_SPEED = {"turing": (0.9, 0.8), "older": (1.0, 0.45)}
DEFAULT_BANDWIDTH = {"apple": 100, "nvidia": 300, "amd": 300, "none": 50}
# Prompt reading is bound by compute, not bandwidth. Until this machine is measured, reading speed is
# guessed as (factor x bandwidth) / active parameters in billions. Apple: measured on an M3 Pro, where
# Qwen3.5-9B and Bonsai 27B both read at about 14.5 x 150 GB/s / params. The others are rough.
READ_PER_BANDWIDTH = {"apple": 14.5, "nvidia": 60.0, "amd": 30.0, "none": 8.0}


@dataclasses.dataclass
class Hardware:
    os: str
    arch: str
    chip: str = ""
    ram_gb: float = 0.0
    gpu: str = "none"            # apple | nvidia | amd | none
    vram_gb: float = 0.0
    gpu_limit_gb: float = 0.0
    bandwidth_gbs: float = 50.0
    wsl: bool = False
    budget_gb: float = 0.0       # memory a model (weights + KV + buffers) may use
    sandbox_memory_gb: float = 0.0
    gpus: int = 0                # NVIDIA/AMD cards counted in vram_gb
    gpu_cores: int = 0           # Apple GPU core count when detected via ioreg
    compute_cap: float = 0.0     # NVIDIA compute capability (8.9 Ada, 9.0 Hopper, 10.x/12.x Blackwell)
    unified: bool = False        # GPU shares system memory (Apple silicon, DGX Spark / GB10, Jetson)
    ram_bandwidth_gbs: float = 80.0   # system RAM, for MoE experts kept in RAM (desktop DDR5 dual channel)
    nodes: int = 1               # machines pooled over llama.cpp RPC (models.cluster)
    # Measured on this machine by `coderunner models bench` (bench.py) or Tier 0 probe (probe.py).
    gen_factor: float = 1.0      # measured / estimated generation speed
    read_k: float = 0.0          # prompt reading: tokens/s x billions of active parameters (0: estimate)
    measured: str = ""           # what the measurement used, e.g. "qwen3.5-9b on ollama, 2026-10-12"
    # Apple Neural Engine telemetry from Tier 0 probe (probe.py), when available.
    ane_cores: int = 0
    ane_tops: float = 0.0
    ane_verified: bool | None = None
    gpu_contention_pct: float | None = None
    # NVIDIA: the newest CUDA the driver runs (0: not read), and whether llama.cpp's CUDA build failed here anyway
    # (runtimes.LlamaCppRuntime.give_up_cuda), which leaves llama.cpp on the processor.
    cuda: float = 0.0
    cuda_failed: bool = False
    driver: float = 0.0          # NVIDIA driver version, major.minor (570.26)

    def to_dict(self) -> dict:
        out = {k: round(v, 2) if isinstance(v, float) else v for k, v in dataclasses.asdict(self).items()}
        if self.gpu == "apple" and self.ram_gb > 0:
            out["tier"] = ram_tier(self.ram_gb)
        return out


def _run(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _read(path: str) -> str:
    try:
        with open(path) as handle:
            return handle.read()
    except OSError:
        return ""


def os_app_reserve_gb(ram_gb: float) -> float:
    """Host memory reserved for macOS, Electron, Chrome and active Core ML buffers.

    Grows sub-linearly with installed RAM and plateaus around 16 GiB so 256-512 GB Macs do not
    lose 25-51 GiB to a linear percentage tax, while 8 GB Macs keep a lean ~2.3 GiB floor.
    """
    return round(min(16.0, max(2.2, 2.0 + 0.06 * min(ram_gb, 64.0) + 0.025 * max(0.0, ram_gb - 64.0))), 2)


def default_apple_gpu_limit(ram_gb: float) -> float:
    """macOS default Metal wired ceiling when iogpu.wired_limit_mb is 0 (auto): ~2/3 on <=24 GB, 3/4 on >=32 GB."""
    return (2.0 / 3.0 if ram_gb <= 24.5 else 0.75) * ram_gb


def safe_wired_limit_gb(ram_gb: float, sandbox_gb: float = 2.0) -> float:
    """Safe raised iogpu.wired_limit_mb ceiling (in GiB) leaving OS, apps, sandbox and 2 GiB safety margin."""
    return max(0.0, min(0.94 * ram_gb, ram_gb - os_app_reserve_gb(ram_gb) - sandbox_gb - 2.0))


def apple_budget(ram_gb: float, gpu_limit_gb: float, sandbox_gb: float, ane_gb: float = 0.0) -> float:
    return max(0.0, min(gpu_limit_gb, ram_gb - sandbox_gb - os_app_reserve_gb(ram_gb) - ane_gb))


# Qwen3.5-4B (or its compact quant where the full one is tight) is the 8 GB default: on the six sample tasks it
# passed 5 against Bonsai 2 4B's 2, and Bonsai sent a message on a draft-only request (29 Nov 2026). A 16 GB Mac
# runs the same model when its memory is short.
SMALL_MAC_CHAT = ("qwen3.5-4b", "qwen3.5-4b-compact")

# Unified RAM tier profiles for Apple Silicon (8 GB through 512 GB).
APPLE_TIERS: tuple[dict, ...] = (
    {"min_gb": 0,   "tier_gb": 8,   "label": "8 GB",   "target_ctx": 16384,  "parallel_tasks": 1, "sandbox_gb": 1.0, "sandbox_on_demand": True,  "driver_mode": "off",         "dedicated_judge": False, "dual_resident": False, "no_mmap": False,
     "default_chat": SMALL_MAC_CHAT},
    # Bonsai 2.5 27B (2-bit) at 32K on CodeRunner's llama.cpp, a tight fit here (9.7 of 10.7 GiB): the owner chose
    # the stronger model over headroom (default_at_target), and every start checks what is free first and loads
    # the low_memory model instead when the 27B would not fit (manager.chat_for_start).
    {"min_gb": 14,  "tier_gb": 16,  "label": "16 GB",  "target_ctx": 32768,  "parallel_tasks": 2, "sandbox_gb": 1.5, "sandbox_on_demand": True,  "driver_mode": "exclusive",   "dedicated_judge": False, "dual_resident": False, "no_mmap": False,
     "default_chat": ("bonsai-2.5-27b",), "default_at_target": True, "low_memory": SMALL_MAC_CHAT},
    {"min_gb": 17,  "tier_gb": 18,  "label": "18 GB",  "target_ctx": 32768,  "parallel_tasks": 2, "sandbox_gb": 2.0, "sandbox_on_demand": True,  "driver_mode": "exclusive",   "dedicated_judge": False, "dual_resident": False, "no_mmap": False},
    {"min_gb": 22,  "tier_gb": 24,  "label": "24 GB",  "target_ctx": 32768,  "parallel_tasks": 2, "sandbox_gb": 2.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": False, "no_mmap": False},
    {"min_gb": 30,  "tier_gb": 32,  "label": "32 GB",  "target_ctx": 65536,  "parallel_tasks": 2, "sandbox_gb": 2.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": False, "no_mmap": False},
    {"min_gb": 34,  "tier_gb": 36,  "label": "36 GB",  "target_ctx": 65536,  "parallel_tasks": 3, "sandbox_gb": 3.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": False, "no_mmap": False},
    {"min_gb": 44,  "tier_gb": 48,  "label": "48 GB",  "target_ctx": 65536,  "parallel_tasks": 3, "sandbox_gb": 4.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": False, "no_mmap": False},
    {"min_gb": 60,  "tier_gb": 64,  "label": "64 GB",  "target_ctx": 131072, "parallel_tasks": 3, "sandbox_gb": 4.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
    {"min_gb": 90,  "tier_gb": 96,  "label": "96 GB",  "target_ctx": 131072, "parallel_tasks": 4, "sandbox_gb": 4.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
    {"min_gb": 120, "tier_gb": 128, "label": "128 GB", "target_ctx": 131072, "parallel_tasks": 4, "sandbox_gb": 8.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
    {"min_gb": 180, "tier_gb": 192, "label": "192 GB", "target_ctx": 131072, "parallel_tasks": 4, "sandbox_gb": 8.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
    {"min_gb": 240, "tier_gb": 256, "label": "256 GB", "target_ctx": 262144, "parallel_tasks": 6, "sandbox_gb": 8.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
    {"min_gb": 480, "tier_gb": 512, "label": "512 GB", "target_ctx": 262144, "parallel_tasks": 6, "sandbox_gb": 8.0, "sandbox_on_demand": False, "driver_mode": "co_resident", "dedicated_judge": True,  "dual_resident": True,  "no_mmap": True},
)


# Discrete NVIDIA cards by their memory (the total over the cards, as nvidia-smi reports it: a 12 GB card says 11.99
# GiB; two 24 GB cards are a 48 GB machine), each with the model it runs by default. The owner's rules (30 Nov 2026):
# up to 24 GB the strongest recent model that fits wholly on the card with vision and 16K of context or more (32K
# where it fits), at 2 bits only where that is what makes a bigger model fit; on 32 and 48 GB ("mid tier") Qwen3.8 27B
# itself, the most precise build that fits with vision at 32K. A default is moved first only wholly on the card, on
# llama.cpp's CUDA build (fit.tier_default_first). A tight fit is accepted for it, as the 16 GB Mac takes Bonsai 2.5
# 27B: the budget already leaves 1 GB of each card free, and every start checks the card's free memory first
# (manager.memory_for). Machines without a usable card get no local model on Linux (no_local).
#  6, 8 GB: Bonsai 2 9B, ternary Qwen3.5-9B (2.56 GB): the biggest at 2 bits that fits, vision at 32K (tight on 6 GB).
#    Its ability is Qwen3.5-9B's less the 2-bit loss (no retention published); Qwen3.5 4B's is 0.5 lower. On the
#    8 GB Mac's sample tasks Qwen3.5 4B beat Bonsai 2 4B, the same model at 2 bits, which says nothing of a 9B.
#  12, 16 GB: Inkling 2 Mini at 2 bits, the owner's choice: their GPU server's Inkling 2 Mini passed research 12/12,
#    world 9/13, everyday 9/14 and real 21/25. Tight on 12 GB (10.3 of 10.5 GB at 32K, counting the 0.93 GB token
#    embedding llama.cpp keeps in system RAM). Bonsai 2.5 27B scores higher in published benchmarks (0.36 to 0.19).
#  24 GB: Qwen3.8 27B at 4 bits (Q4_K_M), tight at 32K: the highest published ability that fits wholly (0.39, against
#    Bonsai 2.5 27B's 0.36, the same model at 2 bits, and Inkling 2 Mini 4-bit's 0.30); about 10 s a step.
#  32 GB: Qwen3.8 27B at 6 bits (21.98 GB, a good fit at 32K). Its Q8_0 would be 30.2 of 30.5 GB: no room beside
#    the desktop on the card.
#  48 GB: Qwen3.8 27B at 8 bits (Q8_0, 28.6 GB).
# From 80 GB ("large", the owner's approval of 1 Dec 2026 for the latest state of the art, nothing released to 30 Nov
# 2026 beating these): also on DGX Spark and Jetson Thor, whose memory is shared (unified: their whole memory is the
# class), and on cards of 80 GB and more with the system RAM for a mixture-of-experts model's experts, Inkling 2
# Small with its experts in RAM first (default_offload: its 4-bit build only with room to spare, the 3-bit one
# also tight; BrowseComp 90.2, MCP Atlas 85.4, DeepSWE 72.1 on its card against MiMo V2.6 Flash's 78.1 and 67.9,
# which the published-score fit puts ahead, 0.81 to 0.73).
#  80 GB: Inkling 2 Mini at 8 bits (22.9 GB): BrowseComp 79.0, SWE-bench Verified 79.2, MCP Atlas 82.7. Ornith 1.5
#    122B at 4 bits (79.7 GB) does not fit.
#  96 GB: Qwen3.8 Flash Next at 3 bits (UD-IQ3_XXS, 83.6 GB).
#  128 GB (DGX Spark and Jetson Thor too, about 115 GB usable): Qwen3.8 Flash Next at 4 bits (UD-IQ4_XS, 93.7 GB).
#  160 GB and up: Qwen3.8 Flash Next at 6 bits (169.2 GB), else 5 bits (158.3 GB), the larger that fits at 32K with
#    vision.
LARGE = {"unified": True, "default_offload": ("inkling-2-small", "inkling-2-small-q3"),
         "offload_tight": ("inkling-2-small-q3",)}
NVIDIA_TIERS: tuple[dict, ...] = (
    {"min_gb": 0, "label": ""},
    {"min_gb": 5, "label": "6 GB", "default_chat": ("bonsai-2-9b",)},
    {"min_gb": 7, "label": "8 GB", "default_chat": ("bonsai-2-9b",)},
    {"min_gb": 11, "label": "12 GB", "default_chat": ("inkling-2-mini-2bit",)},
    {"min_gb": 15, "label": "16 GB", "default_chat": ("inkling-2-mini-2bit",)},
    {"min_gb": 20, "label": "24 GB", "default_chat": ("qwen3.8-27b",)},
    {"min_gb": 30, "label": "32 GB", "default_chat": ("qwen3.8-27b-q6",)},
    {"min_gb": 40, "label": "48 GB", "default_chat": ("qwen3.8-27b-q8",)},
    {"min_gb": 64, "label": "80 GB", "default_chat": ("inkling-2-mini-q8",), **LARGE},
    {"min_gb": 90, "label": "96 GB", "default_chat": ("qwen3.8-flash-next-iq3",), **LARGE},
    {"min_gb": 110, "label": "128 GB", "default_chat": ("qwen3.8-flash-next",), **LARGE},
    {"min_gb": 150, "label": "160 GB", "default_chat": ("qwen3.8-flash-next-q6", "qwen3.8-flash-next-q5"),
     "larger_first": True, **LARGE},
)
SMALL_GPU_GB = 4.5          # a card of 4 GB or less holds no useful model next to its desktop
# llama.cpp's CUDA 12.8 build is compiled for compute capability 5.0 (Maxwell) and up: PTX for 5.0, 6.1, 7.0, 7.5,
# 8.0 and 9.0, kernels for 8.6, 8.9 and 12.0 (ggml/src/ggml-cuda/CMakeLists.txt, b12776).
MIN_COMPUTE_CAP = 5.0


# Why a Linux machine is offered no local model (no_local): the owner's rule (30 Nov 2026) is local models on Linux
# only on an NVIDIA card that runs them well; elsewhere their own model server or Claude, which work anywhere.
NO_LOCAL = {
    "no_gpu": "This computer has no graphics card that can run a local model.",
    "small": "The graphics card is too small for a local model: it needs more than 4 GB.",
    "old_card": "The graphics card is too old for a local model: it needs CUDA compute capability 5.0 or later.",
    "old_driver": "The NVIDIA driver is too old for a local model: it needs version 440.48 or later.",
}


def no_local(hw) -> str:
    """Why this machine gets no local model ("no_gpu", "small", "old_card", "old_driver"), or "" when it does: a
    Linux PC without an NVIDIA card (AMD and processor-only included), with one of 4 GB or less, one older than
    compute capability 5.0, or a driver without Vulkan 1.2, which every build of llama.cpp for the card needs
    (llama_build). DGX Spark and Jetson, which share their memory with the GPU, are not sized like cards."""
    if hw.os != "linux":
        return ""
    if hw.gpu == "nvidia" and 0 < hw.driver < VULKAN_DRIVER:
        return "old_driver"
    if hw.unified:
        return ""
    if hw.gpu != "nvidia":
        return "no_gpu"
    if hw.vram_gb <= SMALL_GPU_GB:
        return "small"
    if 0 < hw.compute_cap < MIN_COMPUTE_CAP:
        return "old_card"
    return ""


def _arch(hw) -> str:
    return (hw.arch or "").lower().replace("amd64", "x86_64").replace("arm64", "aarch64")


def llama_build(hw) -> str:
    """Which of llama.cpp's builds serves models here: "metal" (Apple silicon), "cuda-12.8" (Linux x64 with an NVIDIA
    driver of 570.26 or later), "cuda-13.5" (Linux arm64 with a driver that runs it, CUDA135_KERNELS), "vulkan"
    (another NVIDIA card on Linux with Vulkan 1.2) or "cpu" (everywhere else, and where a GPU build failed here:
    cuda_failed). A driver whose version was not read counts as having Vulkan: the start falls back to "cpu" if not."""
    if hw.os == "darwin":
        return "metal" if hw.gpu == "apple" else "cpu"
    if hw.os != "linux" or hw.gpu != "nvidia" or hw.cuda_failed or 0 < hw.compute_cap < MIN_COMPUTE_CAP:
        return "cpu"
    arch, cap = _arch(hw), round(hw.compute_cap, 1)
    if arch == "x86_64" and hw.cuda >= CUDA_FOR_LLAMA:
        return "cuda-12.8"
    if arch == "aarch64" and (hw.driver >= CUDA135_DRIVER or (hw.driver >= CUDA13_DRIVER and cap in CUDA135_KERNELS)):
        return "cuda-13.5"
    if arch in ("x86_64", "aarch64") and not 0 < hw.driver < VULKAN_DRIVER:
        return "vulkan"
    return "cpu"


def vulkan_speed(hw) -> tuple[float, float]:
    """(writing, reading) speed of llama.cpp's Vulkan build against its CUDA build on this card (VULKAN_SPEED)."""
    return VULKAN_SPEED["turing" if hw.compute_cap == 0 or hw.compute_cap >= 7.5 else "older"]


def vram_tier(vram_gb: float) -> dict:
    """The class of a discrete NVIDIA card's memory (NVIDIA_TIERS)."""
    return dict(next(tier for tier in reversed(NVIDIA_TIERS) if vram_gb >= tier["min_gb"]))


def ram_tier(ram_gb: float) -> dict:
    """Return the Apple Silicon unified RAM tier profile for `ram_gb` (8 GB through 512 GB)."""
    picked = APPLE_TIERS[0]
    for tier in APPLE_TIERS:
        if ram_gb >= tier["min_gb"]:
            picked = tier
    return dict(picked)


SANDBOX_GB = 2.0             # sandbox.memory_gb's default (core/config.py)


def sandbox_reserve_gb(config=None, ram_gb: float | None = None, apple: bool | None = None) -> float:
    """GiB the memory budget keeps for the sandbox VM: sandbox.memory_gb, except that on Apple silicon the
    default gives way to the RAM tier's own sandbox_gb where that is smaller. With the default 2 GB an 8 GB Mac
    had 3.5 GiB left and rejected both Qwen3.5-4B builds its tier names; there the VM starts on demand and the
    tier budgets 1 GB for it. A value the owner set is kept as it is (a saved config holds every setting, so the
    default itself cannot be told from a choice of 2). Tiers of 18 GB and up budget 2 GB or more, so their
    budgets are unchanged (16 GB is capped by the GPU limit)."""
    configured = float((config.get("sandbox.memory_gb") if config is not None else None) or SANDBOX_GB)
    if configured != SANDBOX_GB:
        return configured
    if ram_gb is None or apple is None:
        system, machine = platform.system().lower(), platform.machine().lower()
        if apple is None:
            apple = system == "darwin" and machine == "arm64"
        if ram_gb is None and apple:
            try:
                ram_gb = int((_run(["sysctl", "-n", "hw.memsize"]) or "0").strip()) / GiB
            except ValueError:
                ram_gb = 0.0
    if not apple or not ram_gb:
        return configured
    return min(configured, float(ram_tier(ram_gb)["sandbox_gb"]))


def parallel_tasks(config=None, hw: Hardware | None = None) -> int:
    """Shared local task concurrency and server slot capacity policy across scheduling and llama-server.

    Explicit `agent.parallel_tasks` wins; otherwise Apple Silicon tiers scale from 1 (8 GB) to 6 (256-512 GB),
    defaulting to 2 when neither config nor hardware is provided or on non-Apple hosts.
    """
    set_by_owner = config.get("agent.parallel_tasks") if config is not None else None
    if set_by_owner:
        return max(1, int(set_by_owner))
    if hw is None and config is not None:
        hw = detect(config=config)
    if hw is not None and getattr(hw, "gpu", "") == "apple" and getattr(hw, "ram_gb", 0):
        slots = int(ram_tier(hw.ram_gb)["parallel_tasks"])
        # The shared KV cache must hold each slot's instructions and tool schemas (~9K measured),
        # space for results, and the step judge. At 12K a second warm slot precluded even the first turn.
        context = int(config.get("models.context") or 0) if config is not None else 0
        if context:
            slots = min(slots, max(1, (context - 3000) // 12000))
        return slots
    return 2


def unified_budget(ram_gb: float, sandbox_gb: float) -> float:
    """Linux unified-memory systems (DGX Spark): no wired-memory cap, but the OS and the sandbox share the pool."""
    return max(0.0, ram_gb - sandbox_gb - 4 - 0.05 * ram_gb)


def cpu_budget(ram_gb: float) -> float:
    return max(0.0, min(0.8 * ram_gb, ram_gb - 2))


def apple_gpu_cores(run: Callable[[list[str]], str | None] | None = None) -> int:
    """Apple GPU core count via ioreg (distinguishes binned 30-core M3 Max 36/96 GB from 40-core M3 Max)."""
    out = (run or _run)(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"]) or ""
    match = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
    return int(match.group(1)) if match else 0


def apple_bandwidth(chip: str, ram_gb: float = 0, gpu_cores: int = 0) -> float:
    match = re.search(r"\b(M\d+)(?:\s+(Pro|Max|Ultra))?", chip)
    if not match:
        return DEFAULT_BANDWIDTH["apple"]
    gen, tier = match.group(1), match.group(2) or ""
    name = f"{gen} {tier}".strip()
    # Binned Max chips: 30-core M3 Max ships in 36 GB and 96 GB (300 GB/s); 32-core M4 Max in 36 GB (410 GB/s).
    if name == "M3 Max" and ((0 < gpu_cores <= 30) or (gpu_cores == 0 and 0 < ram_gb <= 36)):
        return BINNED_MAX["M3 Max"]
    if name == "M4 Max" and ((0 < gpu_cores <= 32) or (gpu_cores == 0 and 0 < ram_gb <= 36)):
        return BINNED_MAX["M4 Max"]
    if name in APPLE_BANDWIDTH:
        return APPLE_BANDWIDTH[name]
    if tier == "Ultra":
        return 2 * APPLE_BANDWIDTH.get(f"{gen} Max", APPLE_BANDWIDTH.get(gen, 100) * 4)
    # Newer chips: scale the base chip by tier until the table catches up.
    return APPLE_BANDWIDTH[gen] * TIER_SCALE[tier] if gen in APPLE_BANDWIDTH else DEFAULT_BANDWIDTH["apple"]


def nvidia_bandwidth(name: str) -> float:
    for key, value in NVIDIA_BANDWIDTH.items():  # ordered so "4070 Ti" wins over "4070"
        if key in name:
            return value
    return DEFAULT_BANDWIDTH["nvidia"]


def _nvidia(run) -> list[dict]:
    """Every NVIDIA GPU: name, total and free memory in GiB (None on unified-memory systems), compute capability."""
    out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap",
               "--format=csv,noheader,nounits"])
    if out is None:   # older drivers do not know compute_cap
        out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    gpus = []
    for line in (out or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue

        def number(index: int) -> float | None:
            try:
                return float(parts[index])
            except (IndexError, ValueError):     # "[N/A]" on GB10 and Jetson: memory is shared
                return None
        total, free = number(1), number(2)
        gpus.append({"name": parts[0], "total": total / 1024 if total is not None else None,
                     "free": free / 1024 if free is not None else None, "cap": number(3) or 0.0})
    return gpus


def _driver(run) -> float:
    """The NVIDIA driver's version as major.minor (570.26), which nvidia-smi always reports; 0 when not read."""
    out = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) or ""
    match = re.match(r"\s*(\d+)\.(\d+)", out)
    return float(f"{match.group(1)}.{match.group(2)}") if match else 0.0


def cuda_for(driver: float) -> float:
    """The newest CUDA version a driver runs, 0 when its version is not known. Only whether it reaches
    CUDA_FOR_LLAMA matters."""
    return next(cuda for least, cuda in CUDA_DRIVERS if driver >= least) if driver else 0.0


def _amd(run) -> tuple[str, float, float] | None:
    out = run(["rocm-smi", "--showmeminfo", "vram", "--json"])
    try:
        cards = json.loads(out or "")
    except json.JSONDecodeError:
        return None
    best = None
    for name, card in cards.items():
        try:
            total = int(card["VRAM Total Memory (B)"]) / GiB
            used = int(card["VRAM Total Used Memory (B)"]) / GiB
        except (KeyError, TypeError, ValueError):
            continue
        if best is None or total - used > best[2]:
            best = (name, total, total - used)
    return best


def swap_used_gb(*, run: Callable[[list[str]], str | None] | None = None, system: str | None = None) -> float | None:
    """Current swap in use (GiB) on macOS via `sysctl vm.swapusage`; None when unavailable."""
    system = (system or platform.system()).lower()
    if system != "darwin":
        return None
    out = (run or _run)(["sysctl", "-n", "vm.swapusage"]) or ""
    match = re.search(r"used\s*=\s*([\d.]+)\s*([MGK])", out, re.I)
    if not match:
        return None
    val, unit = float(match.group(1)), match.group(2).upper()
    return round(val / 1024 if unit == "M" else val / (1024 ** 2) if unit == "K" else val, 2)


def live_memory(ram_gb: float = 0, *, run: Callable[[list[str]], str | None] | None = None,
                read: Callable[[str], str] | None = None, system: str | None = None) -> dict:
    """Live memory and swap pressure snapshot: {free_gb, reclaimable_gb, swap_used_gb, wired_gb, pressure}."""
    run_fn, read_fn = run or _run, read or _read
    system = (system or platform.system()).lower()
    free = available_gb(ram_gb, run=run_fn, read=read_fn, system=system)
    info: dict = {"free_gb": round(free, 2) if free is not None else None,
                  "reclaimable_gb": None, "swap_used_gb": None, "wired_gb": None, "pressure": "unknown"}
    if system == "darwin":
        info["swap_used_gb"] = swap_used_gb(run=run_fn, system=system)
        vm = run_fn(["vm_stat"]) or ""
        page_match = re.search(r"page size of (\d+) bytes", vm)
        if page_match:
            page = int(page_match.group(1))
            def pages(label: str) -> int:
                m = re.search(rf"{re.escape(label)}:\s+(\d+)", vm)
                return int(m.group(1)) if m else 0
            reclaimable = (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative")
                           + pages("Pages purgeable")) * page / GiB
            wired = pages("Pages wired down") * page / GiB
            info["reclaimable_gb"] = round(reclaimable, 2)
            info["wired_gb"] = round(wired, 2)
    swap = info["swap_used_gb"] or 0.0
    if free is not None:
        info["pressure"] = "high" if (swap >= 2.5 or (ram_gb and free / max(ram_gb, 1) < 0.2)) else \
            "moderate" if (swap >= 1.0 or (ram_gb and free / max(ram_gb, 1) < 0.35)) else "low"
    return info


def available_gb(ram_gb: float = 0, *, run: Callable[[list[str]], str | None] | None = None,
                 read: Callable[[str], str] | None = None, system: str | None = None) -> float | None:
    """GiB a new process can take right now without the machine swapping, or None where that cannot be read.
    macOS: the kernel's own figure (kern.memorystatus_level, the percentage `memory_pressure` prints) of the
    memory installed. Linux: MemAvailable. A plan says what fits the machine; this says what fits it now, with
    whatever else is open."""
    run, read = run or _run, read or _read
    system = (system or platform.system()).lower()
    try:
        if system == "darwin":
            if not ram_gb:
                ram_gb = int((run(["sysctl", "-n", "hw.memsize"]) or "0").strip()) / GiB
            level = int((run(["sysctl", "-n", "kern.memorystatus_level"]) or "").strip())
            return ram_gb * level / 100 if ram_gb and 0 <= level <= 100 else None
        if system == "linux":
            match = re.search(r"MemAvailable:\s+(\d+)\s*kB", read("/proc/meminfo"))
            return int(match.group(1)) * 1024 / GiB if match else None
    except (OSError, ValueError):
        return None
    return None


def discrete(hw) -> bool:
    """Whether models run in a graphics card's own memory (NVIDIA or AMD), not in memory shared with the system
    (Apple silicon, DGX Spark, Jetson) and not on the processor. `hw` is a Hardware or its to_dict()."""
    get = hw.get if isinstance(hw, dict) else lambda key, default=None: getattr(hw, key, default)
    return get("gpu", "none") in ("nvidia", "amd") and not get("unified", False)


def llama_gpu(hw) -> bool:
    """Whether llama.cpp runs a model's GPU part on the GPU here: Apple silicon (Metal), and an NVIDIA card on Linux
    with one of llama.cpp's GPU builds (llama_build). The build for the processor serves everywhere else."""
    return llama_build(hw) != "cpu"


def on_cpu(hw: Hardware) -> Hardware:
    """The machine as a model sees it that runs on the processor: system memory for all of it, at the memory's
    speed, and no GPU (so no experts kept apart in RAM either)."""
    return dataclasses.replace(hw, gpu="none", unified=False, vram_gb=0.0, gpu_limit_gb=0.0, gpus=0,
                               budget_gb=cpu_budget(hw.ram_gb), bandwidth_gbs=hw.ram_bandwidth_gbs,
                               gen_factor=1.0, read_k=0.0)


def gpu_free_gb(hw, *, run: Callable[[list[str]], str | None] | None = None) -> float | None:
    """GiB of graphics memory free right now on a discrete GPU, summed over the cards a model is split across as its
    budget is (detect), or None: on shared memory, without a GPU, or where it cannot be read."""
    if not discrete(hw):
        return None
    run = run or _run
    gpu = hw.get("gpu") if isinstance(hw, dict) else hw.gpu
    if gpu == "nvidia":
        free = [card["free"] for card in _nvidia(run)]
        return sum(free) if free and None not in free else None
    found = _amd(run)
    return found[2] if found else None


def detect(sandbox_memory_gb: float = 1, *, run: Callable[[list[str]], str | None] | None = None,
           read: Callable[[str], str] | None = None, system: str | None = None,
           machine: str | None = None, config=None) -> Hardware:
    """With `config`, the sandbox reserve comes from sandbox_reserve_gb (what every caller should use);
    a number is for tests and probes that set it themselves."""
    run, read = run or _run, read or _read
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    hw = Hardware(os=system, arch=machine, sandbox_memory_gb=float(sandbox_memory_gb))

    if system == "darwin":
        hw.chip = (run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
        try:
            hw.ram_gb = int((run(["sysctl", "-n", "hw.memsize"]) or "0").strip()) / GiB
        except ValueError:
            pass
        apple = machine == "arm64" or hw.chip.startswith("Apple")
        if config is not None:
            hw.sandbox_memory_gb = sandbox_reserve_gb(config, hw.ram_gb, apple)
        if apple:
            try:
                wired_mb = int((run(["sysctl", "-n", "iogpu.wired_limit_mb"]) or "0").strip())
            except ValueError:
                wired_mb = 0
            hw.gpu, hw.unified = "apple", True
            hw.gpu_cores = apple_gpu_cores(run)
            hw.gpu_limit_gb = wired_mb / 1024 if wired_mb > 0 else default_apple_gpu_limit(hw.ram_gb)
            hw.vram_gb = hw.gpu_limit_gb
            hw.bandwidth_gbs = apple_bandwidth(hw.chip, hw.ram_gb, hw.gpu_cores)
            hw.budget_gb = apple_budget(hw.ram_gb, hw.gpu_limit_gb, hw.sandbox_memory_gb)
            return hw
        hw.budget_gb = cpu_budget(hw.ram_gb)
        return hw

    if system == "linux":
        match = re.search(r"MemTotal:\s+(\d+)\s*kB", read("/proc/meminfo"))
        hw.ram_gb = int(match.group(1)) / 1024 ** 2 if match else 0.0
        hw.wsl = "microsoft" in read("/proc/version").lower()
        cpu = re.search(r"model name\s*:\s*(.+)", read("/proc/cpuinfo"))
        hw.chip = cpu.group(1).strip() if cpu else ""
    if config is not None:
        hw.sandbox_memory_gb = sandbox_reserve_gb(config, hw.ram_gb, False)

    gpus = _nvidia(run)
    if gpus:
        names = [g["name"] for g in gpus]
        hw.gpu, hw.chip, hw.gpus = "nvidia", names[0] if len(set(names)) == 1 else " + ".join(names), len(gpus)
        hw.compute_cap = min(g["cap"] for g in gpus)
        hw.driver = _driver(run)
        hw.cuda = cuda_for(hw.driver)
        hw.bandwidth_gbs = min(nvidia_bandwidth(name) for name in names)
        if any(marker in name for name in names for marker in NVIDIA_UNIFIED) or any(g["total"] is None for g in gpus):
            # DGX Spark / GB10, Jetson: one pool of memory for the OS, the sandbox and the model.
            hw.unified = True
            hw.vram_gb = hw.gpu_limit_gb = hw.ram_gb
            hw.budget_gb = unified_budget(hw.ram_gb, hw.sandbox_memory_gb)
        else:
            # llama.cpp and Ollama split a model across cards; keep ~1 GiB free on each for buffers.
            hw.vram_gb = sum(g["total"] for g in gpus)
            hw.gpu_limit_gb = sum(g["free"] for g in gpus)
            hw.budget_gb = max(0.0, hw.gpu_limit_gb - len(gpus))
        return hw
    found = _amd(run)
    if found:
        name, total, free = found
        hw.gpu, hw.chip, hw.vram_gb, hw.gpu_limit_gb, hw.gpus = "amd", name, total, free, 1
        hw.bandwidth_gbs = DEFAULT_BANDWIDTH["amd"]
        hw.budget_gb = max(0.0, free - 1)
        return hw
    hw.bandwidth_gbs = DEFAULT_BANDWIDTH["none"]
    hw.budget_gb = cpu_budget(hw.ram_gb)
    return hw
