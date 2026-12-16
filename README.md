<div align="center">

# PhyStory

**Persistent Chronological Memory and Real-Time Egocentric World Modeling**

EvoPhys Team

[Technical Report (coming soon)](#citation) · [Website](https://evophys.com/) · [X](https://x.com/EvoPhysTeam)

<img src="assets/teaser.webp" alt="Live interaction with PhyStory" width="100%">

</div>

PhyStory is an egocentric interactive world model driven by hand and camera actions. It keeps minute-scale memory of past observations, follows dexterous bimanual manipulation, and supports sub-second real-time interaction.

## News

- **2026-12**: Technical report coming soon.

## Overview

- **Chronological In-Context Memory.** Up to 2,048 past frames, about 17 minutes at 2 fps, kept in chronological order with their camera poses and bimanual hand skeletons.
- **Delta–Sparse Hybrid DiT.** A 5B-parameter backbone with 23 FlowDelta linear-attention layers and 7 block-sparse attention layers.
- **Real-time streaming.** 54–56 ms per denoising step from 256 to 2,048 memory frames on a single B300.

## Results

| Benchmark | Metric | PhyStory |
|---|---|---:|
| LotusTea-Bench (649 cases) | Memory Score | 73.68 |
| WorldOracle Human Hand, Core (first 30 s) | Validation score | 60.02 |
| WorldOracle Human Hand, Long (full episode) | Validation score | 48.97 |
| WorldMemBench (745 videos) | Object geometry | 0.684 |

We evaluated the same PhyStory checkpoint across all three benchmarks. Both WorldOracle scores come from our local evaluation on the same 20 single-view validation episodes.

## Release Plan

- [ ] Technical report (coming soon)
- [ ] Inference code
- [ ] Model weights

## Citation

```bibtex
@article{evophys2026phystory,
  title   = {PhyStory Technical Report: Persistent Chronological Memory and Real-Time Egocentric World Modeling},
  author  = {{EvoPhys Team}},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Contact

evophys@163.com
