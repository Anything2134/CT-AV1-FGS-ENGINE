use crate::daala::{cdef_find_dir_8x8, hdr_perceptual_scale};
use crate::motion::sample_bilinear;
use crate::scene::analyze_frame_transition_stats;
use crate::types::{
    ChromaSubsampling, ColorRange, ContentType, F32PlaneView, GrainChromaMode, GrainProfile,
    MotionField, PlaneSource10, TransferCurve, YuvFrame,
};
use rayon::prelude::*;
use std::cmp::Ordering;

const BIN_CENTERS: [u8; 8] = [16, 48, 80, 112, 144, 176, 208, 240];

struct BlockSample {
    bin_center: u8,
    sigma_eff: f32,
    sigma_imm: f32,
    blockiness: f32,
    rho: f32,
    detrended: [f32; 256],
}

pub struct MutagenEngine {
    pub no_noise_bias: bool,
    pub digital_mode: Option<u8>,
    pub transfer: TransferCurve,
    pub grain_chroma: GrainChromaMode,
    pub dense_mode: bool,
}

impl MutagenEngine {
    pub fn new(
        no_noise_bias: bool,
        digital_mode: Option<u8>,
        transfer: TransferCurve,
        grain_chroma: GrainChromaMode,
        dense_mode: bool,
    ) -> Self {
        Self {
            no_noise_bias,
            digital_mode,
            transfer,
            grain_chroma,
            dense_mode,
        }
    }

    /// Standard `&[f32]` entry point wrapping the zero-copy `PlaneSource10` analyzer.
    pub fn analyze_frame(
        &self,
        luma: &[f32],
        yuv_opt: Option<&YuvFrame>,
        prev_luma: Option<&[f32]>,
        motion: Option<&MotionField>,
        width: usize,
        height: usize,
        ctype: ContentType,
    ) -> GrainProfile {
        let view = F32PlaneView {
            data: luma,
            width,
            height,
        };
        self.analyze_plane(&view, yuv_opt, prev_luma, motion, ctype)
    }

    /// Zero-copy generic `PlaneSource10` analyzer: runs identically on `F32PlaneView` or
    /// `rav1e`'s native 10-bit `PlaneView10<'a>` without cloning 50 MB frames.
    pub fn analyze_plane<P: PlaneSource10>(
        &self,
        luma_view: &P,
        yuv_opt: Option<&YuvFrame>,
        prev_luma: Option<&[f32]>,
        motion: Option<&MotionField>,
        ctype: ContentType,
    ) -> GrainProfile {
        let width = luma_view.width();
        let height = luma_view.height();
        if width < 16 || height < 16 {
            let mut tmp = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    tmp.push(luma_view.sample_norm(x, y));
                }
            }
            return fallback_analyze_frame(&tmp, width, height);
        }
        let block_size = 16usize;
        let blocks_x = (width / block_size).max(1);
        let blocks_y = (height / block_size).max(1);
        let step_x = if self.dense_mode { 1usize } else { 2usize };

        let max_edge = match ctype {
            ContentType::TwoD => 2.8f32,
            ContentType::ThreeD => 4.2f32,
            ContentType::LiveAction => 5.5f32,
            ContentType::Screen => 2.5f32,
        };

        let cdef_dir_thresh = match ctype {
            ContentType::TwoD => 12.0f32,
            ContentType::ThreeD => 18.0f32,
            ContentType::LiveAction => 28.0f32,
            ContentType::Screen => 10.0f32,
        };

        let is_duplicate_pair = if let Some(prev) = prev_luma {
            let mut luma_ds = Vec::with_capacity((width / 4) * (height / 4));
            let mut prev_ds = Vec::with_capacity((width / 4) * (height / 4));
            let dw = width / 4;
            let dh = height / 4;
            for y in 0..dh {
                for x in 0..dw {
                    luma_ds.push(luma_view.sample_norm(x * 4, y * 4));
                    prev_ds.push(prev[(y * 4) * width + (x * 4)]);
                }
            }
            analyze_frame_transition_stats(&luma_ds, &prev_ds, dw, dh).0
        } else {
            false
        };

        let row_stats: Vec<(Vec<(usize, BlockSample)>, Vec<(usize, f32, f32, bool, bool)>, f32)> = (0..blocks_y)
            .into_par_iter()
            .map(|by| {
                let mut row_samples = Vec::new();
                let mut row_meta = Vec::new();
                let mut row_luma_acc = 0.0f32;
                let mut blk = [0.0f32; 256];

                for bx in (0..blocks_x).step_by(step_x) {
                    let y_start = by * block_size;
                    let x_start = bx * block_size;

                    let mut sum = 0.0f32;
                    let mut sum_x = 0.0f32;
                    let mut sum_y = 0.0f32;
                    let mut sq_sum = 0.0f32;

                    for y in 0..block_size {
                        let dy = (y as f32) - 7.5;
                        for x in 0..block_size {
                            let p = luma_view.sample_norm(x_start + x, y_start + y);
                            blk[y * block_size + x] = p;
                            let dx = (x as f32) - 7.5;
                            sum += p;
                            sq_sum += p * p;
                            sum_x += dx * p;
                            sum_y += dy * p;
                        }
                    }

                    let mean = sum / 256.0;
                    row_luma_acc += mean;
                    let raw_var = ((sq_sum / 256.0) - mean * mean).max(0.0);

                    // Screen-content sub-block features: exact zero variance, unique colors, orthogonal jumps
                    let mut unique_bits = [0u64; 4]; // 256-bit color bitset
                    let mut ortho_jumps = 0usize;
                    let mut diag_jumps = 0usize;
                    for y in 0..16 {
                        for x in 0..16 {
                            let c = blk[y * 16 + x];
                            let q = (c.round().clamp(0.0, 255.0) as usize).min(255);
                            unique_bits[q >> 6] |= 1u64 << (q & 63);
                            if x + 1 < 16 && y + 1 < 16 {
                                let dh = (c - blk[y * 16 + x + 1]).abs();
                                let dv = (c - blk[(y + 1) * 16 + x]).abs();
                                let dd = (c - blk[(y + 1) * 16 + x + 1]).abs();
                                if (dh > 12.0 && dv < 1.0) || (dv > 12.0 && dh < 1.0) {
                                    ortho_jumps += 1;
                                } else if dd > 12.0 && dh > 6.0 && dv > 6.0 {
                                    diag_jumps += 1;
                                }
                            }
                        }
                    }
                    let uniq_cnt: u32 = unique_bits.iter().map(|w| w.count_ones()).sum();
                    let is_zero_var_blk = raw_var < 0.01;
                    let is_ui_edge_blk = uniq_cnt <= 12
                        && ortho_jumps >= diag_jumps * 2 + 2
                        && ortho_jumps >= 4;

                    // Daala 8-angle CDEF check
                    let mut max_cdef_dir_var = 0.0f32;
                    for qy in 0..2 {
                        for qx in 0..2 {
                            let off = (qy * 8) * 16 + (qx * 8);
                            let d = cdef_find_dir_8x8(&blk[off..], 16);
                            if d.dir_var > max_cdef_dir_var {
                                max_cdef_dir_var = d.dir_var;
                            }
                        }
                    }

                    // 8x8 DCT blockiness index (always computed on dense blocks for FramePriors)
                    let mut bound_sum = 0.0f32;
                    let mut inner_sum = 0.0f32;
                    let mut inner_count = 0.0f32;
                    for y in 0..block_size {
                        let row = y * 16;
                        bound_sum += (blk[row + 7] - blk[row + 8]).abs();
                        for x in 2..6 {
                            inner_sum += (blk[row + x] - blk[row + x + 1]).abs();
                            inner_count += 1.0;
                        }
                        for x in 10..14 {
                            inner_sum += (blk[row + x] - blk[row + x + 1]).abs();
                            inner_count += 1.0;
                        }
                    }
                    for x in 0..block_size {
                        bound_sum += (blk[7 * 16 + x] - blk[8 * 16 + x]).abs();
                        for y in 2..6 {
                            inner_sum += (blk[y * 16 + x] - blk[(y + 1) * 16 + x]).abs();
                            inner_count += 1.0;
                        }
                        for y in 10..14 {
                            inner_sum += (blk[y * 16 + x] - blk[(y + 1) * 16 + x]).abs();
                            inner_count += 1.0;
                        }
                    }
                    let blockiness = (bound_sum / 32.0) / (inner_sum / inner_count.max(1.0)).max(0.25);

                    let mut scharr_acc = 0.0f32;
                    let mut scharr_max = 0.0f32;
                    let mut imm_abs = Vec::with_capacity(14 * 14);

                    for y in 1..block_size - 1 {
                        let r0 = (y - 1) * 16;
                        let r1 = y * 16;
                        let r2 = (y + 1) * 16;
                        for x in 1..block_size - 1 {
                            let p00 = blk[r0 + x - 1];
                            let p01 = blk[r0 + x];
                            let p02 = blk[r0 + x + 1];
                            let p10 = blk[r1 + x - 1];
                            let p11 = blk[r1 + x];
                            let p12 = blk[r1 + x + 1];
                            let p20 = blk[r2 + x - 1];
                            let p21 = blk[r2 + x];
                            let p22 = blk[r2 + x + 1];

                            let gx = -3.0 * p00 + 3.0 * p02 - 10.0 * p10 + 10.0 * p12 - 3.0 * p20 + 3.0 * p22;
                            let gy = -3.0 * p00 - 10.0 * p01 - 3.0 * p02 + 3.0 * p20 + 10.0 * p21 + 3.0 * p22;
                            let mag = (gx.abs() + gy.abs()) / 32.0;
                            scharr_acc += mag;
                            if mag > scharr_max {
                                scharr_max = mag;
                            }

                            let imm = (p00 - 2.0 * p01 + p02 - 2.0 * p10 + 4.0 * p11 - 2.0 * p12
                                + p20 - 2.0 * p21 + p22)
                                .abs();
                            imm_abs.push(imm);
                        }
                    }

                    let avg_scharr = scharr_acc / (14.0 * 14.0);
                    row_meta.push((bx, blockiness, avg_scharr, is_zero_var_blk, is_ui_edge_blk));

                    if max_cdef_dir_var > cdef_dir_thresh * 4.5
                        || avg_scharr > max_edge
                        || scharr_max > max_edge * 4.5
                    {
                        continue;
                    }

                    imm_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                    let sigma_imm = (imm_abs[imm_abs.len() / 2] * 1.4826) / 6.0;

                    let slope_x = sum_x / 5440.0;
                    let slope_y = sum_y / 5440.0;

                    let mut detrended = [0.0f32; 256];
                    let mut abs_detrended = Vec::with_capacity(256);
                    let mut sq_diff = 0.0f32;

                    for y in 0..block_size {
                        let dy = (y as f32) - 7.5;
                        for x in 0..block_size {
                            let dx = (x as f32) - 7.5;
                            let r = blk[y * 16 + x] - (mean + slope_x * dx + slope_y * dy);
                            detrended[y * 16 + x] = r;
                            abs_detrended.push(r.abs());
                            sq_diff += r * r;
                        }
                    }

                    abs_detrended.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                    let sigma_detrend = abs_detrended[128] * 1.4826;

                    let mut sigma_eff = sigma_detrend;
                    if let (Some(prev), Some(mf)) = (prev_luma.filter(|_| !is_duplicate_pair), motion) {
                        let mv_idx = by * mf.cols + bx;
                        if mv_idx < mf.vectors.len() {
                            let mv = mf.vectors[mv_idx];
                            if mv.confidence > 0.65 {
                                let mut temp_abs = Vec::with_capacity(256);
                                for y in 0..block_size {
                                    let cy = y_start + y;
                                    for x in 0..block_size {
                                        let cx = x_start + x;
                                        let pred = sample_bilinear(
                                            prev,
                                            width,
                                            height,
                                            (cx as f32) + mv.dx,
                                            (cy as f32) + mv.dy,
                                        );
                                        temp_abs.push((blk[y * 16 + x] - pred).abs());
                                    }
                                }
                                temp_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                                let sigma_temp = (temp_abs[128] * 1.4826) / std::f32::consts::SQRT_2;
                                sigma_eff = sigma_detrend.min(sigma_temp * 1.15);
                            }
                        }
                    }

                    let hdr_w = hdr_perceptual_scale(mean, self.transfer);
                    sigma_eff *= hdr_w;

                    let mut autocorr_acc = 0.0f32;
                    for y in 0..block_size {
                        for x in 0..block_size {
                            let r = detrended[y * 16 + x];
                            if x + 1 < block_size {
                                autocorr_acc += r * detrended[y * 16 + x + 1];
                            }
                            if y + 1 < block_size {
                                autocorr_acc += r * detrended[(y + 1) * 16 + x];
                            }
                        }
                    }

                    let rho = if sq_diff > 1.0 {
                        (autocorr_acc / (2.0 * sq_diff)).clamp(-0.5, 0.99)
                    } else {
                        0.0
                    };

                    let nearest_bin = BIN_CENTERS
                        .iter()
                        .min_by_key(|&&c| ((c as f32) - mean).abs() as i32)
                        .copied()
                        .unwrap_or(128);

                    row_samples.push((
                        bx,
                        BlockSample {
                            bin_center: nearest_bin,
                            sigma_eff,
                            sigma_imm: sigma_imm * hdr_w,
                            blockiness,
                            rho,
                            detrended,
                        },
                    ));
                }

                (row_samples, row_meta, row_luma_acc)
            })
            .collect();

        let mut block_samples = Vec::new();
        let mut blockiness_map_16x16 = vec![1.0f32; blocks_x * blocks_y];
        let mut textures = Vec::new();
        let mut zero_hits = 0usize;
        let mut ui_hits = 0usize;
        let mut meta_total = 0usize;
        let mut luma_sum = 0.0f32;

        for (by, (rs, rm, r_luma)) in row_stats.into_iter().enumerate() {
            luma_sum += r_luma;
            for (bx, blk_b, scharr, is_zero, is_ui) in rm {
                blockiness_map_16x16[by * blocks_x + bx] = blk_b;
                if !self.dense_mode && bx + 1 < blocks_x {
                    blockiness_map_16x16[by * blocks_x + bx + 1] = blk_b;
                }
                textures.push(scharr);
                if is_zero {
                    zero_hits += 1;
                }
                if is_ui {
                    ui_hits += 1;
                }
                meta_total += 1;
            }
            for (_, s) in rs {
                block_samples.push(s);
            }
        }

        let frame_mean_luma = luma_sum / (meta_total.max(1) as f32);
        let zero_var_ratio = (zero_hits as f32) / (meta_total.max(1) as f32);
        let ui_edge_ratio = (ui_hits as f32) / (meta_total.max(1) as f32);
        // Require real orthogonal UI/text edges so solid black fades score 0.0
        let screen_score = if ui_edge_ratio >= 0.12
            || (ui_edge_ratio >= 0.04 && (zero_var_ratio + ui_edge_ratio) > 0.45)
        {
            (ui_edge_ratio * 2.5 + zero_var_ratio * 0.5).clamp(0.55, 1.0)
        } else {
            0.0
        };
        let texture_complexity = if !textures.is_empty() {
            textures.iter().sum::<f32>() / (textures.len() as f32)
        } else {
            1.0
        };

        let mut bin_samples: [Vec<&BlockSample>; 8] = Default::default();
        let mut all_blockiness = Vec::new();
        let mut all_unwanted = Vec::new();
        let mut ar_valid_blocks: Vec<&[f32; 256]> = Vec::new();

        for s in &block_samples {
            all_blockiness.push(s.blockiness);
            let hf_ratio = s.sigma_imm / s.sigma_eff.max(0.05);
            let is_blocky = s.blockiness > 1.75;

            if is_blocky || hf_ratio > 0.85 {
                all_unwanted.push(s.sigma_imm);
            } else {
                all_unwanted.push(s.sigma_imm * 0.35);
            }

            if self.no_noise_bias && is_blocky {
                continue;
            }

            if s.sigma_eff >= 0.95 {
                ar_valid_blocks.push(&s.detrended);
            }

            if let Some(pos) = BIN_CENTERS.iter().position(|&c| c == s.bin_center) {
                bin_samples[pos].push(s);
            }
        }

        let mut rhos = Vec::new();
        let mut profile_sy = Vec::new();
        let mut valid_sigmas = Vec::new();
        let mut hf_ratios = Vec::new();

        for (i, &center) in BIN_CENTERS.iter().enumerate() {
            let samples = &bin_samples[i];
            if samples.is_empty() {
                profile_sy.push((center, 1));
                continue;
            }

            let mut eff_vals: Vec<f32> = samples.iter().map(|s| s.sigma_eff).collect();
            eff_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            let med_eff = eff_vals[eff_vals.len() / 2];

            let h_param = (med_eff * 0.5).max(0.5);
            let mut w_sum = 0.0f32;
            let mut val_sum = 0.0f32;

            for s in samples {
                let diff = s.sigma_eff - med_eff;
                let w = (-(diff * diff) / (2.0 * h_param * h_param)).exp();
                w_sum += w;
                val_sum += w * s.sigma_eff;
                if s.rho > 0.0 {
                    rhos.push(s.rho);
                }
                hf_ratios.push(s.sigma_imm / s.sigma_eff.max(0.05));
            }

            let nlm_sigma = if w_sum > 0.0 { val_sum / w_sum } else { med_eff };
            if nlm_sigma > 0.3 {
                valid_sigmas.push(nlm_sigma);
            }

            let sy_val = match self.digital_mode {
                Some(1) => (nlm_sigma * 2.8).round().clamp(1.0, 255.0) as u8,
                Some(2) => {
                    let celluloid_base = match center {
                        16 | 240 => 1.0,
                        48 | 208 => 2.5,
                        80 | 176 => 4.0,
                        _ => 5.0,
                    };
                    (nlm_sigma * 1.4 + celluloid_base * 0.6).round().clamp(1.0, 255.0) as u8
                }
                _ => {
                    if nlm_sigma > 0.5 {
                        (nlm_sigma * 2.3).round().clamp(1.0, 255.0) as u8
                    } else {
                        1
                    }
                }
            };

            profile_sy.push((center, sy_val));
        }

        let avg_rho = if !rhos.is_empty() {
            rhos.iter().sum::<f32>() / rhos.len() as f32
        } else {
            0.20
        };

        let avg_hf_ratio = if !hf_ratios.is_empty() {
            hf_ratios.iter().sum::<f32>() / hf_ratios.len() as f32
        } else {
            0.60
        };

        let lag: u8 = if let Some(1) = self.digital_mode {
            if avg_hf_ratio > 0.90 { 0 } else { 1 }
        } else if avg_rho > 0.36 {
            1
        } else if avg_rho > 0.20 || avg_hf_ratio > 0.78 {
            2
        } else {
            3
        };

        let authentic_grain_sigma = if !valid_sigmas.is_empty() {
            valid_sigmas.iter().sum::<f32>() / valid_sigmas.len() as f32
        } else {
            0.0
        };

        let unwanted_noise_sigma = if !all_unwanted.is_empty() {
            all_unwanted.iter().sum::<f32>() / all_unwanted.len() as f32
        } else {
            0.0
        };

        let avg_blockiness = if !all_blockiness.is_empty() {
            all_blockiness.iter().sum::<f32>() / all_blockiness.len() as f32
        } else {
            1.0
        };

        let ar_coeffs_y = if lag == 0 {
            vec![]
        } else if ar_valid_blocks.len() >= 32 && authentic_grain_sigma >= 1.15 {
            solve_ar_yule_walker(&ar_valid_blocks, lag)
        } else {
            default_70mm_ar_coeffs(lag)
        };

        // Measure genuine chroma noise and solve chroma AR coefficients when active
        let ar_len_y = 2 * (lag as usize) * ((lag as usize) + 1);
        let ar_len_c = ar_len_y + 1;
        let (chroma_sigma, profile_cb, profile_cr, ar_coeffs_cb, ar_coeffs_cr, chroma_scaling_from_luma) =
            if let Some(yuv) = yuv_opt {
                if yuv.subsampling != ChromaSubsampling::Gray && yuv.chroma_width >= 16 && yuv.chroma_height >= 16 {
                    let (sig_u, ar_u) = analyze_chroma_plane(&yuv.u, yuv.chroma_width, yuv.chroma_height, lag);
                    let (sig_v, ar_v) = analyze_chroma_plane(&yuv.v, yuv.chroma_width, yuv.chroma_height, lag);
                    let avg_c = (sig_u + sig_v) * 0.5;
                    let emit_chroma = match self.grain_chroma {
                        GrainChromaMode::On => true,
                        GrainChromaMode::Off => false,
                        GrainChromaMode::Auto => self.digital_mode.is_some() && avg_c >= 0.75,
                    };
                    if emit_chroma && avg_c >= 0.35 {
                        let cb_val = (sig_u * 2.1).round().clamp(1.0, 24.0) as u8;
                        let cr_val = (sig_v * 2.1).round().clamp(1.0, 24.0) as u8;
                        (
                            avg_c,
                            vec![(16, 1), (64, cb_val), (128, cb_val), (192, cb_val), (240, 1)],
                            vec![(16, 1), (64, cr_val), (128, cr_val), (192, cr_val), (240, 1)],
                            ar_u,
                            ar_v,
                            false,
                        )
                    } else {
                        (avg_c, vec![], vec![], vec![0; ar_len_c], vec![0; ar_len_c], true)
                    }
                } else {
                    (0.0, vec![], vec![], vec![0; ar_len_c], vec![0; ar_len_c], true)
                }
            } else {
                (0.0, vec![], vec![], vec![0; ar_len_c], vec![0; ar_len_c], true)
            };

        GrainProfile {
            lag,
            ar_coeffs_y,
            ar_coeffs_cb,
            ar_coeffs_cr,
            profile_sy,
            profile_cb,
            profile_cr,
            chroma_scaling_from_luma,
            avg_sigma: authentic_grain_sigma,
            chroma_sigma,
            unwanted_noise_sigma,
            blockiness: avg_blockiness,
            blockiness_map_16x16,
            block_cols_16: blocks_x,
            block_rows_16: blocks_y,
            mean_luma: frame_mean_luma,
            texture_complexity,
            hf_ratio: avg_hf_ratio,
            screen_score,
        }
    }
}

fn analyze_chroma_plane(plane: &[f32], width: usize, height: usize, lag: u8) -> (f32, Vec<i32>) {
    let ar_len_y = 2 * (lag as usize) * ((lag as usize) + 1);
    let ar_len_c = ar_len_y + 1;

    if width < 16 || height < 16 {
        return (0.0, vec![0; ar_len_c]);
    }

    let bx_count = width / 16;
    let by_count = height / 16;
    let mut imm_abs = Vec::new();
    let mut flat_blocks: Vec<[f32; 256]> = Vec::new();

    for by in 0..by_count {
        for bx in 0..bx_count {
            let x0 = bx * 16;
            let y0 = by * 16;
            let mut sum = 0.0f32;
            let mut edge_acc = 0.0f32;
            let mut det = [0.0f32; 256];

            for y in 0..16 {
                let row = (y0 + y) * width + x0;
                for x in 0..16 {
                    let p = plane[row + x];
                    sum += p;
                    det[y * 16 + x] = p;
                    if x > 0 && x < 15 && y > 0 && y < 15 {
                        let imm = (plane[row + x - width - 1]
                            - 2.0 * plane[row + x - width]
                            + plane[row + x - width + 1]
                            - 2.0 * plane[row + x - 1]
                            + 4.0 * p
                            - 2.0 * plane[row + x + 1]
                            + plane[row + x + width - 1]
                            - 2.0 * plane[row + x + width]
                            + plane[row + x + width + 1])
                            .abs();
                        imm_abs.push(imm);
                        edge_acc += (p - plane[row + x + 1]).abs() + (p - plane[row + x + width]).abs();
                    }
                }
            }

            if edge_acc / 196.0 < 2.2 {
                let mean = sum / 256.0;
                for v in &mut det {
                    *v -= mean;
                }
                flat_blocks.push(det);
            }
        }
    }

    let sigma = if !imm_abs.is_empty() {
        imm_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        (imm_abs[imm_abs.len() / 2] * 1.4826) / 6.0
    } else {
        0.0
    };

    let mut coeffs = if lag == 0 {
        vec![0]
    } else if sigma >= 0.75 && flat_blocks.len() >= 12 {
        let refs: Vec<&[f32; 256]> = flat_blocks.iter().collect();
        let mut c = solve_ar_yule_walker(&refs, lag);
        c.push(0); // Independent chroma-from-luma tap = 0
        c
    } else {
        // Gentle isotropic lag-1 weights embedded in causal layout
        let mut c = vec![0i32; ar_len_c];
        let base = default_70mm_ar_coeffs(lag);
        for (i, &v) in base.iter().enumerate() {
            c[i] = v / 2;
        }
        c
    };

    coeffs.resize(ar_len_c, 0);
    (sigma, coeffs)
}

pub fn default_70mm_ar_coeffs(lag: u8) -> Vec<i32> {
    match lag {
        3 => vec![
             0,  0,  0,  1,  0,  0,  0,
             0, -1,  1,  3,  1, -1,  0,
             0,  1,  4, 10,  4,  1,  0,
             1,  3, 10,
        ],
        2 => vec![
            -1,  1,  3,  1, -1,
             1,  4, 10,  4,  1,
             3, 10,
        ],
        1 => vec![
            4, 12, 4,
            12,
        ],
        _ => vec![],
    }
}

pub fn solve_ar_yule_walker(blocks: &[&[f32; 256]], lag: u8) -> Vec<i32> {
    let l = lag as isize;
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    for dy in -l..=0 {
        for dx in -l..=l {
            if dy == 0 && dx >= 0 {
                break;
            }
            offsets.push((dx, dy));
        }
    }

    let n = offsets.len();
    if n == 0 {
        return vec![];
    }

    let max_shift = (2 * l) as usize;
    let span = 2 * max_shift + 1;
    let mut cov_sum = vec![0.0f64; span * span];
    let mut cov_cnt = vec![0u64; span * span];

    for blk in blocks {
        for y in 0..16isize {
            for x in 0..16isize {
                let c = blk[(y * 16 + x) as usize] as f64;
                for dy in -(2 * l)..=(2 * l) {
                    let ny = y + dy;
                    if !(0..16).contains(&ny) {
                        continue;
                    }
                    for dx in -(2 * l)..=(2 * l) {
                        let nx = x + dx;
                        if !(0..16).contains(&nx) {
                            continue;
                        }
                        let idx = ((dy + 2 * l) as usize) * span + ((dx + 2 * l) as usize);
                        cov_sum[idx] += c * (blk[(ny * 16 + nx) as usize] as f64);
                        cov_cnt[idx] += 1;
                    }
                }
            }
        }
    }

    let raw_gamma = |dx: isize, dy: isize| -> f64 {
        let idx = ((dy + 2 * l) as usize) * span + ((dx + 2 * l) as usize);
        if cov_cnt[idx] > 0 {
            cov_sum[idx] / (cov_cnt[idx] as f64)
        } else {
            0.0
        }
    };

    let gamma = |dx: isize, dy: isize| -> f64 {
        0.25 * (raw_gamma(dx, dy) + raw_gamma(-dx, dy) + raw_gamma(dy, dx) + raw_gamma(-dy, dx))
    };

    let var0 = gamma(0, 0).max(1e-6);
    let mut mat_r = vec![0.0f64; n * n];
    let mut vec_r = vec![0.0f64; n];

    for i in 0..n {
        let (xi, yi) = offsets[i];
        vec_r[i] = gamma(xi, yi);
        for j in 0..n {
            let (xj, yj) = offsets[j];
            mat_r[i * n + j] = gamma(xi - xj, yi - yj);
        }
        mat_r[i * n + i] += 0.04 * var0;
    }

    let mut chol = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mat_r[i * n + j];
            for k in 0..j {
                sum -= chol[i * n + k] * chol[j * n + k];
            }
            if i == j {
                if sum <= 1e-12 {
                    return default_70mm_ar_coeffs(lag);
                }
                chol[i * n + j] = sum.sqrt();
            } else {
                chol[i * n + j] = sum / chol[j * n + j];
            }
        }
    }

    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = vec_r[i];
        for k in 0..i {
            sum -= chol[i * n + k] * y[k];
        }
        y[i] = sum / chol[i * n + i];
    }

    let mut a = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= chol[k * n + i] * a[k];
        }
        a[i] = sum / chol[i * n + i];
    }

    let l1_norm: f64 = a.iter().map(|v| v.abs()).sum();
    let damp = if l1_norm > 0.65 { 0.65 / l1_norm } else { 1.0 };

    a.into_iter()
        .map(|v| (v * damp * 64.0).round().clamp(-128.0, 127.0) as i32)
        .collect()
}

pub fn fallback_analyze_frame(luma: &[f32], width: usize, height: usize) -> GrainProfile {
    let block_size = 16;
    let blocks_x = width / block_size;
    let blocks_y = height / block_size;
    if blocks_x == 0 || blocks_y == 0 {
        let total_pixels = (width * height).max(1) as f32;
        let frame_mean_luma = luma.iter().sum::<f32>() / total_pixels;
        return GrainProfile {
            lag: 2,
            ar_coeffs_y: default_70mm_ar_coeffs(2),
            ar_coeffs_cb: vec![0; 13],
            ar_coeffs_cr: vec![0; 13],
            profile_sy: BIN_CENTERS.iter().map(|&c| (c, 1)).collect(),
            profile_cb: vec![],
            profile_cr: vec![],
            chroma_scaling_from_luma: true,
            avg_sigma: 0.0,
            chroma_sigma: 0.0,
            unwanted_noise_sigma: 0.0,
            blockiness: 1.0,
            blockiness_map_16x16: vec![],
            block_cols_16: 0,
            block_rows_16: 0,
            mean_luma: frame_mean_luma,
            texture_complexity: 1.0,
            hf_ratio: 0.60,
            screen_score: 0.0,
        };
    }
    let total_pixels = (width * height).max(1) as f32;
    let frame_mean_luma = luma.iter().sum::<f32>() / total_pixels;

    let mut sigmas = Vec::new();
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let y_start = by * block_size;
            let x_start = bx * block_size;
            let mut sum = 0.0f32;
            for y in 0..block_size {
                for x in 0..block_size {
                    sum += luma[(y_start + y) * width + (x_start + x)];
                }
            }
            let mean = sum / 256.0;
            let mut sq_diff = 0.0f32;
            for y in 0..block_size {
                for x in 0..block_size {
                    let r = luma[(y_start + y) * width + (x_start + x)] - mean;
                    sq_diff += r * r;
                }
            }
            sigmas.push((sq_diff / 256.0).sqrt());
        }
    }

    sigmas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let avg_sigma = if !sigmas.is_empty() { sigmas[sigmas.len() / 2] } else { 0.0 };

    let profile_sy = BIN_CENTERS
        .iter()
        .map(|&c| (c, (avg_sigma * 2.0).round().clamp(1.0, 255.0) as u8))
        .collect();

    GrainProfile {
        lag: 2,
        ar_coeffs_y: default_70mm_ar_coeffs(2),
        ar_coeffs_cb: vec![0; 13],
        ar_coeffs_cr: vec![0; 13],
        profile_sy,
        profile_cb: vec![],
        profile_cr: vec![],
        chroma_scaling_from_luma: true,
        avg_sigma,
        chroma_sigma: 0.0,
        unwanted_noise_sigma: avg_sigma * 0.5,
        blockiness: 1.0,
        blockiness_map_16x16: vec![1.0; blocks_x * blocks_y],
        block_cols_16: blocks_x,
        block_rows_16: blocks_y,
        mean_luma: frame_mean_luma,
        texture_complexity: 1.5,
        hf_ratio: 0.60,
        screen_score: 0.0,
    }
}

/// Classifies content into Screen, 2D Anime, 3D CGI, or LiveAction using
/// unique color counts, exact zero-variance blocks, orthogonal UI edges, and pixel run ratios.
/// Returns true when >92% of sampled pixels sit at clipped black (<=24) or white (>=232),
/// preventing pure black fade-in intros on frame 0 from locking content classification.
pub fn is_blank_frame(luma: &[f32]) -> bool {
    if luma.is_empty() {
        return true;
    }
    let mut clipped = 0usize;
    let mut count = 0usize;
    for &p in luma.iter().step_by(16) {
        if p <= 24.0 || p >= 232.0 {
            clipped += 1;
        }
        count += 1;
    }
    (clipped as f32) / (count.max(1) as f32) > 0.92
}

pub fn classify_frame_auto(luma: &[f32], width: usize, height: usize) -> ContentType {
    let block_size = 16;
    let blocks_x = width / block_size;
    let blocks_y = height / block_size;

    let stats: Vec<(usize, usize, usize, usize, usize)> = (0..blocks_y)
        .into_par_iter()
        .map(|by| {
            let mut active = 0usize;
            let mut cel_flat = 0usize;
            let mut cgi_smooth = 0usize;
            let mut zero_var_blocks = 0usize;
            let mut screen_ui_blocks = 0usize;

            for bx in 0..blocks_x {
                let y_start = by * block_size;
                let x_start = bx * block_size;
                let mut sum = 0.0f32;
                let mut sq_sum = 0.0f32;
                let mut identical_pairs = 0usize;
                let mut unique_bits = [0u64; 4];
                let mut ortho_jumps = 0usize;
                let mut diag_jumps = 0usize;

                for y in 0..block_size {
                    let row = (y_start + y) * width + x_start;
                    for x in 0..block_size {
                        let p = luma[row + x];
                        sum += p;
                        sq_sum += p * p;
                        let q = (p.round().clamp(0.0, 255.0) as usize).min(255);
                        unique_bits[q >> 6] |= 1u64 << (q & 63);
                        if x + 1 < block_size {
                            let dh = (p - luma[row + x + 1]).abs();
                            if dh < 0.15 {
                                identical_pairs += 1;
                            }
                            if y + 1 < block_size {
                                let dv = (p - luma[row + width + x]).abs();
                                let dd = (p - luma[row + width + x + 1]).abs();
                                if (dh > 12.0 && dv < 1.0) || (dv > 12.0 && dh < 1.0) {
                                    ortho_jumps += 1;
                                } else if dd > 12.0 && dh > 6.0 && dv > 6.0 {
                                    diag_jumps += 1;
                                }
                            }
                        }
                    }
                }

                let mean = sum / 256.0;
                let var = ((sq_sum / 256.0) - (mean * mean)).max(0.0);
                let uniq_cnt: u32 = unique_bits.iter().map(|w| w.count_ones()).sum();

                if var < 0.01 {
                    zero_var_blocks += 1;
                }
                if uniq_cnt <= 12 && ortho_jumps >= diag_jumps * 2 + 2 && ortho_jumps >= 4 {
                    screen_ui_blocks += 1;
                }

                if mean <= 24.0 || mean >= 232.0 {
                    continue;
                }

                active += 1;
                let zero_diff_ratio = (identical_pairs as f32) / 240.0;

                if var < 1.6 && zero_diff_ratio > 0.55 {
                    cel_flat += 1;
                } else if var < 8.5 && zero_diff_ratio > 0.42 {
                    cgi_smooth += 1;
                }
            }
            (active, cel_flat, cgi_smooth, zero_var_blocks, screen_ui_blocks)
        })
        .collect();

    let total_blocks = (blocks_x * blocks_y).max(1) as f32;
    let zero_var_ratio = (stats.iter().map(|s| s.3).sum::<usize>() as f32) / total_blocks;
    let ui_edge_ratio = (stats.iter().map(|s| s.4).sum::<usize>() as f32) / total_blocks;

    if ui_edge_ratio >= 0.12 || (ui_edge_ratio >= 0.04 && (zero_var_ratio + ui_edge_ratio) > 0.45) {
        return ContentType::Screen;
    }

    let total_active: usize = stats.iter().map(|s| s.0).sum();
    if total_active < 16 {
        return ContentType::LiveAction;
    }

    let total_cel: usize = stats.iter().map(|s| s.1).sum();
    let total_cgi: usize = stats.iter().map(|s| s.2).sum();

    let cel_ratio = (total_cel as f32) / (total_active as f32);
    let smooth_ratio = ((total_cel + total_cgi) as f32) / (total_active as f32);

    if cel_ratio > 0.34 {
        ContentType::TwoD
    } else if smooth_ratio > 0.48 && cel_ratio > 0.18 {
        ContentType::ThreeD
    } else {
        ContentType::LiveAction
    }
}

pub fn eotf_to_linear(v: f32, transfer: TransferCurve) -> f32 {
    let vc = v.clamp(0.0, 1.0);
    match transfer {
        TransferCurve::Pq => {
            let m1 = 0.1593017578125f32;
            let m2 = 78.84375f32;
            let c1 = 0.8359375f32;
            let c2 = 18.8515625f32;
            let c3 = 18.6875f32;
            let vp = vc.powf(1.0 / m2);
            let num = (vp - c1).max(0.0);
            let den = (c2 - c3 * vp).max(1e-6);
            (num / den).powf(1.0 / m1) * (10000.0 / 203.0)
        }
        TransferCurve::Hlg => {
            let a = 0.17883277f32;
            let b = 0.28466892f32;
            let c = 0.55991073f32;
            if vc <= 0.5 {
                (vc * vc) / 3.0
            } else {
                (((vc - c) / a).exp() + b) / 12.0
            }
        }
        TransferCurve::Sdr | TransferCurve::Auto => vc.powf(2.4),
    }
}

pub fn generate_iso_photon_profile(
    iso: u32,
    width: usize,
    height: usize,
    transfer: TransferCurve,
    color_range: ColorRange,
    pure_digital: bool,
) -> (u8, Vec<i32>, Vec<(u8, u8)>) {
    let luma_pts: [u8; 14] = if color_range == ColorRange::Full {
        [0, 12, 32, 54, 76, 98, 120, 142, 164, 186, 208, 230, 250, 255]
    } else {
        [16, 19, 38, 58, 77, 96, 116, 135, 155, 174, 193, 213, 232, 235]
    };

    let (min_l, max_l) = if color_range == ColorRange::Full {
        (0.0f32, 255.0f32)
    } else {
        (16.0f32, 235.0f32)
    };

    let iso_scale = ((iso as f32) / 200.0).sqrt();
    let res_scale = ((1920.0 * 1080.0) / ((width * height).max(1) as f32))
        .powf(0.15)
        .clamp(0.80, 1.30);

    let mut sy_points = Vec::with_capacity(14);
    for (idx, &luma) in luma_pts.iter().enumerate() {
        if idx == 0 || idx == luma_pts.len() - 1 {
            sy_points.push((luma, 1));
            continue;
        }

        let norm_v = (((luma as f32) - min_l) / (max_l - min_l)).clamp(0.0, 1.0);
        let lin_light = eotf_to_linear(norm_v, transfer);
        let toe_boost = if norm_v <= 0.04 { 0.85 } else { 0.0 };

        let shot_curve = match transfer {
            TransferCurve::Pq => 1.8 + 1.6 * lin_light.clamp(0.0, 2.5).powf(0.35),
            TransferCurve::Hlg => 1.9 + 1.8 * lin_light.clamp(0.0, 1.5).sqrt(),
            _ => 1.7 + 2.2 * lin_light.powf(0.25),
        };

        let val = ((shot_curve + toe_boost) * iso_scale * res_scale)
            .round()
            .clamp(1.0, 255.0) as u8;
        sy_points.push((luma, val));
    }

    let lag = if pure_digital {
        0
    } else if height >= 2160 {
        3
    } else {
        2
    };

    (lag, default_70mm_ar_coeffs(lag), sy_points)
}

pub fn get_subtle_70mm_profile(
    ctype: ContentType,
    scene_mean_luma: f32,
    color_range: ColorRange,
) -> (u8, Vec<i32>, Vec<(u8, u8)>) {
    let lag = match ctype {
        ContentType::TwoD | ContentType::Screen => 2,
        ContentType::ThreeD => 2,
        ContentType::LiveAction => 3,
    };

    let luma_weight = (scene_mean_luma / 128.0).clamp(0.6, 1.4);

    let mut raw_sy: Vec<(u8, u8)> = match ctype {
        ContentType::Screen => vec![(16, 1), (128, 1), (235, 1)],
        ContentType::TwoD => {
            vec![
                (16, 1),
                (32, 1),
                (64, (2.0 * luma_weight).round() as u8),
                (96, (3.0 * luma_weight).round() as u8),
                (128, (4.0 * luma_weight).round() as u8),
                (160, (3.0 * luma_weight).round() as u8),
                (192, 2),
                (224, 1),
                (235, 1),
            ]
        }
        ContentType::ThreeD => {
            vec![
                (16, 1),
                (32, 2),
                (64, (3.0 * luma_weight).round() as u8),
                (96, (4.0 * luma_weight).round() as u8),
                (128, (5.0 * luma_weight).round() as u8),
                (160, (4.0 * luma_weight).round() as u8),
                (192, 3),
                (224, 1),
                (240, 1),
            ]
        }
        ContentType::LiveAction => {
            vec![
                (16, 1),
                (28, 2),
                (48, (3.0 * luma_weight).round() as u8),
                (72, (5.0 * luma_weight).round() as u8),
                (96, (6.0 * luma_weight).round() as u8),
                (120, (7.0 * luma_weight).round() as u8),
                (144, (6.0 * luma_weight).round() as u8),
                (168, (5.0 * luma_weight).round() as u8),
                (192, 4),
                (216, 2),
                (232, 1),
                (240, 1),
            ]
        }
    };

    if color_range == ColorRange::Full {
        raw_sy[0].0 = 0;
        let last = raw_sy.len() - 1;
        raw_sy[last].0 = 255;
    }

    let cleaned_sy = raw_sy.into_iter().map(|(l, v)| (l, v.clamp(1, 255))).collect();
    (lag, default_70mm_ar_coeffs(lag), cleaned_sy)
}
