# CT-AV1-FGS-ENGINE

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-1.70%2B-orange.svg)](https://www.rust-lang.org/)
[![Version](https://img.shields.io/badge/version-3.1.1-green.svg)](https://github.com/Anything2134/CT-AV1-FGS-ENGINE)

A standalone, psychovisual **AV1 Film Grain Synthesis (FGS)** profiler, **Daala-guided motion-compensated auto-denoiser/degrainer**, and **SVT-AV1 4.3.0+ grain event engine** written in pure Rust (`ct_fgs_engine` library + `ct-av1-fgs-engine` CLI).

> *`v3.1.1` serves as the hardened, Prometheus-ready standalone release prior to native internal integration with **CT-AV1 "Prometheus"**.*

---

## Core Architecture & Modules

The codebase is organized into 10 focused Rust files inside `src/`:

| Module | Responsibility |
| :--- | :--- |
| **`src/lib.rs`** | Public library API (`ct_fgs_engine`) exposing `FramePriors`, `PlaneSource10`, `PlaneView10`, `YuvFrame10Ref`, `MutagenEngine`, `denoiser`, `daala`, and `scene` (`default-features = false` drops CLI deps). |
| **`src/main.rs`** | Two-layer progressive CLI orchestrator (`--tune`, `--grain`, `--source-repair`, `--mctf-radius`, `--export-priors`, `--force-type screen`), per-scene `ScreenContent` adaptation, bit-exact duplicate frame cloning, and deterministic `BTreeMap` streaming. |
| **`src/types.rs`** | Shared enums (`TuneProfile`, `GrainPolicy`, `SourceRepairMode`, `ContentType`, `ColorRange`, `Av1anEncoder`), zero-copy strided `u16` ingestion traits (`PlaneSource10` / `PlaneView10` / `YuvFrame10Ref` for `MutagenEngine`; `to_yuv_frame` materializes owned `YuvFrame` when MCTF buffering is used), dense `FramePriors`, and FGS entry types. |
| **`src/daala.rs`** | Clean-room **Daala 8-angle 8×8 CDEF directional variance finder**, **`daala_dist_8x8`** (`c1 = 25.0`, `c2 = 156.25`), and **HDR `PQ`/`HLG` JND scaling**. |
| **`src/y4m.rs`** | Atomic Y4M/VPY parser & writer supporting **8, 9, 10, 12, 14, and 16-bit** with exact power-of-2 bit-shift scaling (`val / 2^(bd-8)`), `GRAY`/`4:2:0`/`4:2:2`/`4:4:4`, `Full`/`Limited` range, explicit `PQ`/`HLG` detection, and **4×4 Bayer TPDF dithering**. |
| **`src/motion.rs`** | Pure-Rust hierarchical coarse-to-fine **Diamond Motion Estimation** with **4×4 Walsh-Hadamard SATD**, global camera-shake seed, 3×3 MV median smoothing, half-pixel refinement, and **`mc-use-chroma`**. |
| **`src/scene.rs`** | Single-pass scene cut detector inspired by `av-scenechange` (directional Intra SATD, motion-compensated Inter SATD, block importance diff, 32-bin Bhattacharyya histogram), **additive + multiplicative fade normalization**, **8×8 max-MAD duplicate frame guard**, and Av1an JSON/CSV parser. |
| **`src/mutagen.rs`** | **Mutagen v2**: Zero-copy `PlaneSource10` analysis, Daala CDEF + 3×3 Scharr edge rejection, 2D planar detrending, Immerkaer MAD, dense 16×16 Wang/Muijs DCT blockiness map, temporal MC noise verification (with duplicate-frame guard), NLM consensus, **D4-symmetrized Yule-Walker Cholesky AR solver** (Y + Cb/Cr), `ScreenContent` detection, and ISO EOTF curves. |
| **`src/denoiser.rs`** | Zero-dependency Rust **Daala-Guided MCTF + Directional Bilateral + Multi-Radius Debander**: 3×3 mosquito clamp, bidirectional fade-compensated MCTF with 3×3 occlusion guard, **MCTF temporal-consensus microtexture preservation (`tw >= 1.5`)**, **directional CDEF-guided bilateral**, **multi-radius deterministic `SplitMix64` debander + TPDF dither**, **HDR `PQ`/`HLG` scaling**, **duplicate-frame cloning**, and dense `FramePriors` emission (interpolated per luma bin). |
| **`src/fgs_out.rs`** | Invariant-IV-compliant `filmgrn1` writer (`100ns`, `frames`, duration-weighted `global`), perceptual zone clustering & **`--emit-av1an-zones`**, full-chroma `FILM_GRAIN_EVENT` JSONL/C-bridge, `FramePriors` JSONL, and `ct_fgs_vs.py`. |

---

## Installation & Compilation

Requires Rust (`cargo`), `ffmpeg`, and optionally `vapoursynth` (`vspipe` for `.vpy` inputs).

```bash
git clone https://github.com/Anything2134/CT-AV1-FGS-ENGINE.git
cd CT-AV1-FGS-ENGINE

cargo build --release
cargo install --path .

```

Key CLI Options

| Flag                           | Values / Default                                           | Purpose                                                                         |
| :----------------------------- | :--------------------------------------------------------- | :------------------------------------------------------------------------------ |
| **`--tune`**                   | `auto`, `film`, `clean`, `anime`, `screen`, `hdr` (`auto`) | High-level psychovisual tuning profile.                                         |
| **`--grain`**                  | `auto`, `hybrid`, `preserve`, `synthesize`, `off` (`auto`) | High-level grain policy (`hybrid` retains 50% + complementary FGS).             |
| **`--source-repair`**          | `auto`, `off`, `deblock`, `deband`, `full` (`auto`)        | Controls selective 8×8 deblocking and multi-radius deterministic debanding.     |
| **`--force-type`**             | `2d`, `3d`, `live_action`, `screen`                        | Overrides automatic content-type classification.                                |
| **`--mctf-radius`**            | `1` or `2` (`1`)                                           | Temporal MCTF radius (`1` = fast 3-frame default, `2` = deep 5-frame archival). |
| **`--output-y4m`**             | Path or `-`                                                | Native zero-dependency Rust denoised/degrained Y4M stream output.               |
| **`--grain-retain`**           | `0.0..100.0`                                               | Percentage of authentic grain preserved in video after auto-degraining.         |
| **`--fgs-balance`**            | `complement`, `linear`, `full` (`complement`)              | Variance compensation ($\sqrt{1 - r^2}$) between retained grain and FGS.        |
| **`--iso` / `--photon-noise`** | `50..25600` / `1..64`                                      | Physical ISO photon-shot noise curve (SDR BT.1886, HDR PQ, HLG).                |
| **`--export-priors`**          | Path                                                       | Exports dense per-frame `FramePriors` diagnostics as JSONL.                     |
| **`--time-unit`**              | `100ns`, `frames`, `global` (`100ns`)                      | Timestamp mode in `filmgrn1` output (`100ns` for SVT-AV1 4.3.0+).               |
| **`--emit-av1an-zones`**       | Path                                                       | Emits merged per-zone `t=0` tables and ready-to-use `zones.txt` for Av1an.      |

Recommended Production Workflows

1. Zero-Dependency Rust Daala-Guided Denoiser + SVT-AV1 4.3.0+ (100ns)

# Step 1: Analyze source and emit 50%-complementary 100ns FGS table
ct-av1-fgs-engine \
    -i "input.mkv" \
    -o "70mm_comp50.tbl" \
    --tune film \
    --grain hybrid \
    --scenes scenes.csv \
    --time-unit 100ns

# Step 2: Denoise/degrain in pure Rust and pipe straight to SVT-AV1
ct-av1-fgs-engine \
    -i "input.mkv" \
    -o /dev/null \
    --tune film \
    --grain hybrid \
    --scenes scenes.csv \
    --output-y4m - | SvtAv1EncApp -i stdin --fgs-table 70mm_comp50.tbl --preset 4 --crf 24 -b output.ivf

2. Av1an Parallel Chunking with Merged --zones

ct-av1-fgs-engine \
    -i "input.mkv" \
    --tune anime \
    --grain synthesize \
    --scenes scenes.csv \
    --emit-chunk-tables ./zones_tbl \
    --emit-av1an-zones zones.txt \
    --av1an-encoder svt-av1 \
    --zone-merge-threshold 1.0

# Pass --zones without --fgs-table inside -v
av1an -i "input.mkv" -e svt-av1 -s scenes.csv --zones zones.txt -v " --crf 24 --preset 4 " -o output.mkv

3. Single Duration-Weighted Global Table for Av1an

ct-av1-fgs-engine -i "input.mkv" -o "global_70mm.tbl" --tune film --grain synthesize --time-unit global
av1an -i "input.mkv" -e svt-av1 -v " --crf 24 --fgs-table global_70mm.tbl " -o output.mkv

4. SVT-AV1 4.3.0+ FILM_GRAIN_EVENT C Bridge

ct-av1-fgs-engine \
    -i "input.mkv" \
    --tune film \
    --grain synthesize \
    --emit-fgs-events grain_events.jsonl \
    --emit-svt-c-bridge ./svt_bridge

Patent & License Transparency

All signal processing components—including 4×4 Walsh-Hadamard SATD, Diamond
Block Motion Estimation (mc-use-chroma), Daala 8-angle 8×8 CDEF direction
finding, daala_dist perceptual variance weighting, 3×3 Scharr edge detection, 2D
planar linear-trend detrending, Immerkaer Laplacian MAD, Wang/Muijs 8×8 DCT
blockiness metrics, Non-Local Means consensus, MCTF temporal-consensus
filtering, adaptive directional bilateral filtering, multi-radius deterministic
debanding, 4×4 Bayer TPDF dithering, and classical 1927 Yule-Walker normal
equations via Cholesky decomposition—are clean-room implementations of
public-domain mathematical algorithms containing no patented or GPL-encumbered
third-party code.

Licensed under the Apache License, Version 2.0. See the LICENSE file for
details. 
