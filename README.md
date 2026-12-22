<div align="center">

# PhyStory

**Persistent Chronological Memory and Real-Time Egocentric World Modeling**

EvoPhys Team

[Project Page](https://evophys.com/models/phystory/) · [Technical Report](https://evophys.com/research/phystory/) · [PDF](https://evophys.com/research/phystory/PhyStory.pdf) · [Hugging Face](https://huggingface.co/EvoPhys-AI/PhyStory) · [WMData](https://github.com/EvoPhys-AI/WMData) · [LotusTea-Bench](https://github.com/EvoPhys-AI/LotusTea) · [X](https://x.com/EvoPhysTeam)

<img src="assets/teaser.webp" alt="Live interaction with PhyStory" width="100%">

</div>

Viewpoint navigation observes a static world; egocentric manipulation mutates it. Tracking post-intervention state requires knowing how intervening hand actions superseded earlier observations long after modified objects leave view. **PhyStory** is a 5B-parameter, vision- and action-conditioned egocentric world model driven by 6DoF head poses and bimanual 21-joint hand skeletons (no text prompts, CFG = 1.0). It learns minute-scale causal persistence over unpruned chronological memory and distills into a 3-step real-time closed-loop streaming model.

This repository provides the **inference-only** release of PhyStory: exact 30-block hybrid DiT model definitions (23 FlowDelta + 7 Routed Sparse layers), forward-only CUDA and Moore Threads MUSA kernels, Step-0 clip caching, bounded-slot paged memory, stateless BF16 Wan2.2 VAE streaming, and offline/streaming rollout engines.

## Repository Layout

```text
phystory/
├── config.py               # Hugging Face PhyStory-Base-5B & PhyStory-Streaming-5B config schemas
├── model_loader.py         # Strict 1,453-tensor safetensors loader (1,384 BF16 + 69 FP32)
├── attention/
│   ├── flowdelta.py        # 23-layer Framewise Bidirectional FlowDelta (P4-D) linear attention
│   ├── short_conv.py       # 4-tap depthwise TemporalKeyConv
│   ├── sparse_routing.py   # 7-layer VSA2 Routed Block-Sparse Softmax attention
│   ├── layout.py           # 3D (4x4x4 / 2x2x2) CubeLayout & chronological RoPE
│   ├── memory_cache.py     # Step-0 ClipMemoryCache, ClipRouteCache & cached target block runner
│   └── camera_hand.py      # FP64 boundary-relative SE(3) pose & frame indexing utilities
├── kernels/
│   ├── cuda/               # Forward-only CUDA kernels (SM90 / SM100 / SM103) & JIT loaders
│   └── musa/               # Forward-only Moore Threads MTT S5000 (MP31) TileLang & MATE kernels
└── runtime/
    ├── engine.py           # Unified PhyStoryEngine (Base 5B & Streaming 5B, CUDA / MUSA / CPU)
    ├── musa_engine.py      # Native MTT S5000 streaming engine (CPU FP64 poses, zero GPU FP64)
    ├── memory_arena.py     # Two-tier bounded-slot 4-frame atomic PagedMemoryArena
    ├── epoch_gauge.py      # Optional Epoch-Gauge amortized Step-0 prefill controller
    └── vae_stream.py       # Stateless BF16 Wan2.2 3D VAE streaming wrapper
diffsynth/                  # Inference-only Wan2.2 backbone & WMData WMTRAIN_MODEL_ROOT interface
scripts/
├── infer_base.py           # Offline long-horizon rollout CLI (PhyStory-Base-5B)
└── infer_streaming.py      # Real-time interactive streaming CLI (PhyStory-Streaming-5B)
```

## Installation

```bash
git clone https://github.com/EvoPhys-AI/PhyStory.git
cd PhyStory
pip install -e ".[dev]"
```

For NVIDIA Blackwell/Hopper CUDA JIT extensions, ensure a matching CUDA Toolkit (`nvcc`) is available on `PATH`. For Moore Threads MTT S5000 (MUSA MP31), install `torch_musa`, `mate`, and `tilelang` from your MUSA container environment.

## Quickstart

Download `Wan2.2_VAE.pth` from [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). PhyStory DiT weights (`PhyStory-Base-5B/model.safetensors` or `PhyStory-Streaming-5B/model.safetensors`) are downloaded automatically from [`EvoPhys-AI/PhyStory`](https://huggingface.co/EvoPhys-AI/PhyStory) or loaded from a local directory.

### Offline Long-Horizon Rollout (`PhyStory-Base-5B`)

```bash
python scripts/infer_base.py \
  --checkpoint EvoPhys-AI/PhyStory \
  --subfolder PhyStory-Base-5B \
  --vae-path /path/to/Wan2.2_VAE.pth \
  --init-image /path/to/frame0.png \
  --poses /path/to/c2ws.npy \
  --steps 25 \
  --memory-bin 512 \
  --output rollout_base.mp4
```

### Real-Time Streaming Rollout (`PhyStory-Streaming-5B`, CUDA or MUSA)

```bash
python scripts/infer_streaming.py \
  --checkpoint EvoPhys-AI/PhyStory \
  --subfolder PhyStory-Streaming-5B \
  --vae-path /path/to/Wan2.2_VAE.pth \
  --init-image /path/to/frame0.png \
  --poses /path/to/c2ws.npy \
  --memory-slots 160 \
  --output rollout_streaming.mp4
```

### Python API & `WMData` Integration

```python
import torch
from phystory import PhyStoryConfig, build_phystory_dit, load_phystory_dit

# Inspect architecture on meta device without downloading weights (1,453 tensors, 5.57B params)
dit = build_phystory_dit(PhyStoryConfig.base_5b(), device="meta")

# Load published weights strictly from Hugging Face
dit, cfg = load_phystory_dit("EvoPhys-AI/PhyStory", subfolder="PhyStory-Base-5B", device="cuda:0")
```

To use this repository as the model root for [`EvoPhys-AI/WMData`](https://github.com/EvoPhys-AI/WMData):

```bash
export WMTRAIN_MODEL_ROOT=/path/to/PhyStory
```

## Design

- **Decouple causal learning from cache eviction.** Foundation pre-training never uses paged contexts: active 30 fps chunks attend over an unpruned chronological history of up to 2,048 frames archived at 2 fps (~17 min, >160k tokens at 480×640) paired with boundary-relative 6DoF poses, bimanual skeletons, and timestamps, avoiding retrieval heuristics that truncate off-frustum action chains. Two-tier bounded-slot paging (4-frame atomic blocks) applies only during streaming serving.
- **Delta–Sparse Hybrid DiT (zero dense global attention).** Thirty DiT blocks (5.57B DiT parameters, denoted 5B) separate mutable state integration from spatial detail retrieval: 23 **FlowDelta** linear-attention layers integrate each frame synchronously along the exact continuous-time delta-rule ODE flow (degree-4 minimax polynomial, 1-Lipschitz bounded state), interleaved with 7 memory-routed block-sparse layers (VSA/VSA2).
- **Step-0 memory caching.** Clean memory tokens never attend to noisy chunk latents, so memory states and sparse routes are computed once at Step 0 per chunk and reused across remaining steps. On 1× B300 (Base 5B, `K = 8`, DiT-only at 480×640), cached denoising latency stays at 54.1–56.2 ms/step from 256 to 2,048 frames (3.73× faster per cached step / 3.41× per full chunk than dense FlashAttention-4 at 2,048 frames, −34.7% peak VRAM).
- **CausalStream 3-NFE streaming.** Prefix-aligned horizon distillation (`K = 8 → 4`), residual-orthogonalized Self-Forcing distribution matching, and online perceptual RL compress the 25-step foundation teacher into 3-step **PhyStory Streaming 5B** (16 frames = 533.3 ms/chunk at 30 fps).
- **Unified CUDA & MUSA inference runtime.** Inference and evaluation run symmetrically on NVIDIA Blackwell/Hopper (CUDA) and Moore Threads MTT S5000 (native MUSA, >0.9997 30-block DiT output cosine similarity vs. B200 across 11 configs up to 512 frames; ≤0.35 pt delta on LotusTea-Bench).

## Results

### Benchmarks

| Benchmark | Metric | PhyStory Base 5B | PhyStory Streaming 5B (3-NFE) | Reference Baselines |
|---|---|---:|---:|---|
| [LotusTea-Bench](https://github.com/EvoPhys-AI/LotusTea) (649 cases*) | Memory Score ↑ | 73.77 | **73.79** | 54.79 (Seedance 2.0, Text-Control) · 33.68 (GE-SIM 2B, Direct-Action) · 3.31 (RynnWorld 5B, Visual-Signal) |
| WorldOracle Human Hand, Core (30 s) | Overall ↑ | **61.23** | 60.47 | 52.53 (JCV) · 51.62 (OSCAR) |
| WorldOracle Human Hand, Long (~2 min) | Overall ↑ | **50.77** | 50.40 | 40.71 (OSCAR) · 39.07 (JCV) |
| WorldMemBench (210 trajectories) | Object Geometry ↑ | **0.793** | — | 0.761 (HY-WorldPlay 8B) · 0.518 (Matrix-Game 3, 5B) |

<sub>
*LotusTea-Bench evaluates 649 curated cases per embodiment (1,947 total evaluation instances across 3 embodiments in the published dataset); PhyStory is evaluated on the 649 human-hand cases.<br>
Checkpoints: <b>PhyStory Base 5B</b> (K = 8, 25 steps, CFG = 1.0, unpruned 2 fps history up to 2,048 frames) and <b>PhyStory Streaming 5B</b> (K = 4, 3-NFE, CFG = 1.0, unadapted streaming weights with exact per-chunk prefill at M = 256).<br>
Protocols: LotusTea-Bench is our companion benchmark (Gate 94.45% / 97.23%, M@P 78.10 / 75.89); baselines come from the published leaderboard under each family's native conditioning modality (Text-Control models use text prompts without camera/hand trajectories). WorldMemBench is evaluated zero-shot on Base 5B (Object Appearance 0.786 vs. HY-WorldPlay 8B 0.879); baselines come from the published leaderboard. WorldOracle (PhyStory and all baselines) is evaluated locally from released weights across 20 validation episodes (4 tasks × 5 episodes) under one shared official VLM judge.
</sub>

### Real-Time Streaming Efficiency (480×640, BF16)

| Serving Configuration (`PhyStory Streaming 5B`, K = 4, 3-NFE) | Hardware | Cycle / Cadence ↓ | Pipeline Latency ↓ | Real-Time Factor ↓ |
|---|---|---:|---:|---:|
| Decoupled VAE (`M = 160`) | 2× B300 | 393 ms | 393 ms | 0.737 s/s |
| Epoch-Gauge (`E = 4`, `M = 256`) | 1× B300 | 405 ms | 405 ms | 0.760 s/s |
| Decoupled VAE (`M = 32 → 128`) | 2× H100 | 440–478 ms | 440–478 ms | 0.826–0.896 s/s |
| Parallel Pipeline (`M = 32 → 256`) | 8× MTT S5000 | 409–450 ms | 1,070–1,270 ms | 0.77–0.84 s/s |

<sub>
Unquantized BF16 DiT + stateless single-frame target RGB decode, reported as mean chunk times (1× B300 Epoch-Gauge P50 is 374 ms / 0.701 s/s). Real-Time Factor = Cycle/Cadence ÷ 533.3 ms (&lt; 1.0 s/s runs faster than real time; on 8× MTT S5000, end-to-end pipeline latency is 1.07–1.27 s). Effective closed-loop action-to-display latency additionally includes chunk-horizon lookahead and playout buffering.
</sub>

## Limitations

- **Compact 5B capacity:** Reduced-density memory tokenization (80 memory vs. 300 chunk tokens/latent) and a 5B text-free backbone trade off fine textures, small text, and steep vertical camera tilts relative to larger 8B–33B or closed video models; 3-NFE compression further reduces 2-min visual sharpness (WorldOracle Visual 38.79 → 35.34).
- **2 fps archiving & multi-minute drift:** Uniform 2 fps archiving can undersample rapid sub-second motion across chunk boundaries, and multi-minute closed-loop rollouts without external 3D re-anchoring still accumulate residual pose and contact drift.
- **Control & prefill scope:** Conditioning covers 6DoF head pose and 21-joint bimanual hand skeletons only (no language instructions, full-body motion, or force/tactile feedback). Unamortized Step-0 prefill scales linearly with active slot count `O(N)`, requiring bounded-slot paging or `E = 4` amortization in extended sessions.

## Release Plan

| Artifact | Scope | Status |
|---|---|---|
| **Technical Report** | Architecture, training, systems, and evaluation report | Released ([Web](https://evophys.com/research/phystory/) · [PDF](https://evophys.com/research/phystory/PhyStory.pdf)) |
| **PhyStory Base 5B** | 25-step (`K = 8`, CFG = 1.0) foundation weights, up to 2,048 chronological frames | Released ([Hugging Face](https://huggingface.co/EvoPhys-AI/PhyStory)) |
| **PhyStory Streaming 5B** | 3-NFE (`K = 4`, CFG = 1.0) real-time streaming weights | Released ([Hugging Face](https://huggingface.co/EvoPhys-AI/PhyStory)) |
| **WMData Toolkit** | SE(3) camera & 21-joint hand standardization, quality filtering, decontamination | Released ([EvoPhys-AI/WMData](https://github.com/EvoPhys-AI/WMData)) |
| **Inference Stack (CUDA & MUSA)** | PhyStory DiT definitions, FlowDelta & routed sparse forward kernels, Step-0 caching & streaming runtime | Released (this repository) |

## Citation

```bibtex
@techreport{evophys2026phystory,
  author      = {{EvoPhys Team}},
  title       = {{PhyStory Technical Report: Persistent Chronological Memory and Real-Time Egocentric World Modeling}},
  institution = {EvoPhys AI},
  year        = {2026},
  url         = {https://evophys.com/research/phystory/PhyStory.pdf}
}
```

## License

Code and model weights are released under the [Apache-2.0 License](LICENSE) (Copyright 2026 EvoPhys Team).

## Contact

contact@evophys.com
