# CT-AV1-FGS-ENGINE

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-1.70%2B-orange.svg)](https://www.rust-lang.org/)
[![Version](https://img.shields.io/badge/version-3.0.0-green.svg)](https://github.com/Anything2134/CT-AV1-FGS-ENGINE)

A standalone, psychovisual **AV1 Film Grain Synthesis (FGS)** profiler, **Daala-guided motion-compensated auto-denoiser/degrainer**, and **SVT-AV1 4.3.0+ grain event engine** written in pure Rust (`ct_fgs_engine` library + `ct-av1-fgs-engine` CLI).

---

## Core Architecture & Modules

The codebase is organized into 10 focused Rust files inside `src/`:

| Module | Responsibility |
| :--- | :--- |
| **`src/lib.rs`** | Public library API (`ct_fgs_engine`) exposing `FramePriors`, `MutagenEngine`, `denoiser`, `daala`, and `scene` (`default-features = false` drops CLI deps). |
| **`src/main.rs`** | Two-layer progressive CLI orchestrator (`--tune`, `--grain`, `--source-repair` + full algebraic overrides) and deterministic `BTreeMap` streaming ring buffer. |
| **`src/types.rs`** | Shared enums (`TuneProfile`, `GrainPolicy`, `SourceRepairMode`, `ContentType`, `ColorRange`, `Av1anEncoder`), `YuvFrame`, `FramePriors`, and FGS entry types. |
| **`src/daala.rs`** | Clean-room **Daala 8-angle $8\times 8$ CDEF directional variance finder**, **`daala_dist_8x8`** perceptual variance-ratio kernel, and **HDR `PQ`/`HLG` JND scaling**. |
| **`src/y4m.rs`** | Atomic Y4M/VPY parser & writer supporting **8, 9, 10, 12, 14, and 16-bit** (`GRAY`/`mono`, `4:2:0`, `4:2:2`, `4:4:4`), `Full`/`Limited` range, HDR tags, `Fnum:den` framerates, and **4×4 Bayer TPDF dithering**. |
| **`src/motion.rs`** | Pure-Rust hierarchical coarse-to-fine **Diamond Motion Estimation** with **4×4 Walsh-Hadamard SATD**, half-pixel bilinear refinement, and **`mc-use-chroma`** (Y+Cb+Cr matching). |
| **`src/scene.rs`** | Single-pass scene cut detector inspired by `av-scenechange` (directional Intra SATD, motion-compensated Inter SATD, block importance diff, 32-bin Bhattacharyya histogram), **fade DC drift**, **duplicate anime frame detection**, and universal Av1an JSON/CSV parser. |
| **`src/mutagen.rs`** | **Mutagen v2**: Daala CDEF + 3×3 Scharr edge rejection, 2D planar linear-trend subtraction, Immerkaer MAD, Wang/Muijs 8×8 DCT blockiness, temporal MC noise verification, NLM consensus, **Yule-Walker Cholesky AR solver**, chroma MAD, and ISO EOTF curves. |
| **`src/denoiser.rs`** | Zero-dependency Rust **Daala-Guided MCTF + Angle-Guided Directional Bilateral + Selective Deblocker**: 3×3 mosquito clamp, 5-frame fade-compensated MCTF with 3×3 occlusion guard, **`daala_dist` perceptual denoise brake**, `--grain-retain` blending, and `FramePriors` emission. |
| **`src/fgs_out.rs`** | Invariant-IV-compliant `filmgrn1` writer (`100ns`, `frames`, duration-weighted `global`), perceptual zone clustering & **`--emit-av1an-zones`**, `FILM_GRAIN_EVENT` JSONL/C-bridge, `FramePriors` JSONL, and `ct_fgs_vs.py`. |

---

## Installation & Compilation

Requires Rust (`cargo`), `ffmpeg`, and optionally `vapoursynth` (`vspipe` for `.vpy` inputs).

```bash
git clone https://github.com/Anything2134/CT-AV1-FGS-ENGINE.git
cd CT-AV1-FGS-ENGINE

cargo build --release
cargo install --path .

```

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
av1an -i "input.mkv" -e svt-av1 -s scenes.csv --zones zones.txt -v " --crf 24 --preset 4 " -o "output.mkv"

3. Single Duration-Weighted Global Table for Av1an

ct-av1-fgs-engine -i "input.mkv" -o "global_70mm.tbl" --tune film --grain synthesize --time-unit global
av1an -i "movie.mkv" -e svt-av1 -v " --crf 24 --fgs-table global_70mm.tbl " -o output.mkv

4. SVT-AV1 4.3.0+ FILM_GRAIN_EVENT C Bridge

ct-av1-fgs-engine \
    -i "input.mkv" \
    --tune film \
    --grain synthesize \
    --emit-fgs-events grain_events.jsonl \
    --emit-svt-c-bridge ./svt_bridge

5. VapourSynth .vpy Input Notes

  - Ensure the final .vpy output node is integer planar YUV or GRAY
    (YUV420P8/P10/P12/P16, YUV422P*, YUV444P*, GRAY8/16). RGB and float32
    (RGBS/YUV420PS) are rejected with a clear reminder to convert via
    core.resize.
  - If your .vpy alters frame counts or FPS (e.g., std.Trim() or
    vivtc.VDecimate() IVTC), omit --scenes so the built-in scene detector
    analyzes the filtered timeline accurately.

Patent & License Transparency

All signal processing components—including 4×4 Walsh-Hadamard SATD, Diamond
Block Motion Estimation (mc-use-chroma), Daala 8-angle 8\times 8 CDEF direction
finding, daala_dist perceptual variance weighting, 3×3 Scharr edge detection, 2D
planar linear-trend detrending, Immerkaer Laplacian MAD, Wang/Muijs 8×8 DCT
blockiness metrics, Non-Local Means consensus, MCTF Wiener shrinkage, adaptive
directional bilateral filtering, 4×4 Bayer TPDF dithering, and classical 1927
Yule-Walker normal equations via Cholesky decomposition—are clean-room
implementations of public-domain mathematical algorithms containing no patented
or GPL-encumbered third-party code.

Licensed under the Apache License, Version 2.0. See the LICENSE file for
details. 
