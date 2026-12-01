use crate::daala::{cdef_find_dir_8x8, hdr_perceptual_scale, CdefDirection8x8};
use crate::motion::{estimate_motion_field_yuv, sample_bilinear};
use crate::types::{
    ChromaSubsampling, FramePriors, GrainProfile, MotionField, SourceRepairMode, TransferCurve,
    YuvFrame,
};
use rayon::prelude::*;

// 64 precomputed orthogonal integer tap offsets spanning radii 8..20 pixels for multi-radius debanding.
const DEBAND_OFFSETS: [(isize, isize); 64] = [
    (8, 1),   (9, 2),   (10, 3),  (11, 4),  (12, 5),  (13, 6),  (14, 7),  (15, 8),
    (16, 9),  (17, 6),  (18, 4),  (19, 2),  (12, 0),  (14, 2),  (16, 5),  (18, 8),
    (9, 7),   (10, 8),  (11, 9),  (12, 10), (13, 11), (14, 12), (15, 13), (8, 8),
    (10, 10), (12, 12), (14, 14), (7, 10),  (6, 12),  (5, 14),  (4, 16),  (3, 18),
    (2, 15),  (1, 13),  (0, 11),  (8, 4),   (9, 5),   (10, 6),  (11, 7),  (12, 8),
    (13, 9),  (14, 10), (15, 11), (16, 10), (17, 9),  (18, 6),  (19, 5),  (20, 1),
    (15, 3),  (16, 1),  (17, 3),  (18, 2),  (11, 13), (10, 15), (9, 17),  (8, 18),
    (7, 16),  (6, 14),  (5, 12),  (4, 11),  (3, 9),   (2, 10),  (1, 17),  (0, 19),
];

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline]
fn plane_mean_and_std(plane: &[f32]) -> (f32, f32) {
    let n = plane.len().max(1) as f32;
    let mut sum = 0.0f32;
    let mut sq = 0.0f32;
    for &p in plane {
        sum += p;
        sq += p * p;
    }
    let mean = sum / n;
    let std = ((sq / n) - mean * mean).max(0.0).sqrt();
    (mean, std)
}

pub fn spatial_impulse_clamp(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut out = plane.to_vec();
    if width < 3 || height < 3 {
        return out;
    }

    out.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        if y == 0 || y == height - 1 {
            return;
        }
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;

        for x in 1..width - 1 {
            let n0 = plane[r0 + x - 1];
            let n1 = plane[r0 + x];
            let n2 = plane[r0 + x + 1];
            let n3 = plane[r1 + x - 1];
            let center = plane[r1 + x];
            let n4 = plane[r1 + x + 1];
            let n5 = plane[r2 + x - 1];
            let n6 = plane[r2 + x];
            let n7 = plane[r2 + x + 1];

            let min_n = n0.min(n1).min(n2).min(n3).min(n4).min(n5).min(n6).min(n7);
            let max_n = n0.max(n1).max(n2).max(n3).max(n4).max(n5).max(n6).max(n7);
            row_out[x] = center.clamp(min_n, max_n);
        }
    });

    out
}

fn gaussian_prefilter_3x3(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut out = plane.to_vec();
    if width < 3 || height < 3 {
        return out;
    }

    out.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        if y == 0 || y == height - 1 {
            return;
        }
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;

        for x in 1..width - 1 {
            let sum = plane[r0 + x - 1]
                + 2.0 * plane[r0 + x]
                + plane[r0 + x + 1]
                + 2.0 * plane[r1 + x - 1]
                + 4.0 * plane[r1 + x]
                + 2.0 * plane[r1 + x + 1]
                + plane[r2 + x - 1]
                + 2.0 * plane[r2 + x]
                + plane[r2 + x + 1];
            row_out[x] = sum * 0.0625;
        }
    });

    out
}

fn compute_detail_protection_mask(
    pref_plane: &[f32],
    width: usize,
    height: usize,
    detail_protect: f32,
    texture_complexity: f32,
    transfer: TransferCurve,
) -> Vec<f32> {
    let mut mask = vec![0.0f32; width * height];
    if width < 3 || height < 3 || detail_protect <= 0.0 {
        return mask;
    }

    let auto_protect = detail_protect * (1.0 + (texture_complexity - 1.5).max(0.0) * 0.12);
    let edge_floor = (5.5 / auto_protect.max(0.1)).clamp(2.0, 15.0);
    let edge_span = (9.0 / auto_protect.max(0.1)).clamp(3.0, 20.0);

    mask.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        if y == 0 || y == height - 1 {
            return;
        }
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;

        for x in 1..width - 1 {
            let p00 = pref_plane[r0 + x - 1];
            let p01 = pref_plane[r0 + x];
            let p02 = pref_plane[r0 + x + 1];
            let p10 = pref_plane[r1 + x - 1];
            let p11 = pref_plane[r1 + x];
            let p12 = pref_plane[r1 + x + 1];
            let p20 = pref_plane[r2 + x - 1];
            let p21 = pref_plane[r2 + x];
            let p22 = pref_plane[r2 + x + 1];

            let gx = -3.0 * p00 + 3.0 * p02 - 10.0 * p10 + 10.0 * p12 - 3.0 * p20 + 3.0 * p22;
            let gy = -3.0 * p00 - 10.0 * p01 - 3.0 * p02 + 3.0 * p20 + 10.0 * p21 + 3.0 * p22;
            let hdr_w = hdr_perceptual_scale(p11, transfer);
            let mag = ((gx.abs() + gy.abs()) / 32.0) * hdr_w;

            row_out[x] = ((mag - edge_floor) / edge_span).clamp(0.0, 1.0);
        }
    });

    mask
}

/// Adaptive directional bilateral + selective 8x8 deblocker:
/// - Skips blurring when grain_retain == 100% and source has negligible unwanted noise
/// - Attenuates spatial smoothing proportionally when MCTF aligned fine microtexture (`tw >= 1.5`)
/// - Widens to 5x5 on shaken/occluded pixels (`tw < 0.55`) to prevent noisy blotches
#[allow(clippy::too_many_arguments)]
fn adaptive_bilateral_deblock(
    plane: &[f32],
    temp_weights: &[f32],
    edge_mask: Option<&[f32]>,
    cdef_dirs: &[CdefDirection8x8],
    b8_cols: usize,
    b8_rows: usize,
    width: usize,
    height: usize,
    profile: &GrainProfile,
    denoise_strength: f32,
    retain_weight: f32,
    transfer: TransferCurve,
    source_repair: SourceRepairMode,
) -> Vec<f32> {
    let mut out = plane.to_vec();
    if width < 5 || height < 5 || denoise_strength <= 0.001 {
        return out;
    }

    let enable_deblock = match source_repair {
        SourceRepairMode::Off | SourceRepairMode::Deband => false,
        SourceRepairMode::Deblock | SourceRepairMode::Full => true,
        SourceRepairMode::Auto => profile.blockiness > 1.50,
    };

    let noise_only_need = ((profile.unwanted_noise_sigma - 0.30).max(0.0) * 1.4
        + if enable_deblock { 0.45 } else { 0.0 })
        .clamp(0.0, 0.85);
    let blend_cap = (1.0 - retain_weight).max(noise_only_need).clamp(0.0, 1.0);
    if blend_cap <= 0.01 {
        return out;
    }

    let eff_sigma = (profile.unwanted_noise_sigma + profile.avg_sigma * (1.0 - retain_weight) * 0.75)
        .max(0.55);
    let base_sigma = (eff_sigma * 1.60 * denoise_strength).clamp(0.7, 7.5);
    let base_inv_2s2 = 1.0 / (2.0 * base_sigma * base_sigma);

    out.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        if y < 2 || y >= height - 2 {
            return;
        }
        let row_off = y * width;
        let b8y = (y / 8).min(b8_rows.saturating_sub(1));
        let on_y_bound = enable_deblock && (y % 8 == 0 || y % 8 == 7);

        for x in 2..width - 2 {
            let b8x = (x / 8).min(b8_cols.saturating_sub(1));
            let cdir = cdef_dirs[b8y * b8_cols + b8x];
            let em = edge_mask.map(|m| m[row_off + x]).unwrap_or(0.0);

            let dir_coherence = ((cdir.dir_var - 18.0) / 24.0).clamp(0.0, 1.0);
            if em > 0.90 && dir_coherence < 0.25 {
                continue;
            }

            let tw = temp_weights[row_off + x];
            let low_temp = tw < 0.55;
            let shake_boost = if low_temp {
                1.0 + (0.55 - tw) * 1.45
            } else {
                1.0
            };

            let mctf_preserve = if tw >= 1.5 {
                (1.5 / tw).clamp(0.25, 1.0)
            } else {
                1.0
            };

            let center = plane[row_off + x];
            let hdr_w = hdr_perceptual_scale(center, transfer).max(0.45);
            let inv_2s2 = base_inv_2s2 * (hdr_w * hdr_w);

            let on_x_bound = enable_deblock && (x % 8 == 0 || x % 8 == 7);
            let local_inv = if on_x_bound || on_y_bound {
                (inv_2s2 * 0.45) / shake_boost
            } else {
                inv_2s2 / shake_boost
            };

            let (tx, ty) = cdir.tangent;
            let mut w_sum = 1.0f32;
            let mut acc = center;

            let rad: isize = if low_temp { 2 } else { 1 };

            for dy in -rad..=rad {
                let ny = (y as isize + dy) as usize;
                let nrow = ny * width;
                for dx in -rad..=rad {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x as isize + dx) as usize;
                    let sample = plane[nrow + nx];
                    let diff = sample - center;

                    let iso_w = if dx.abs() <= 1 && dy.abs() <= 1 {
                        if dx == 0 || dy == 0 { 0.85 } else { 0.60 }
                    } else {
                        0.32
                    };
                    let dist_perp = (-(dx as f32) * ty + (dy as f32) * tx).abs();
                    let aligned_w = if dist_perp <= 0.75 { 1.0 } else { 0.15 };
                    let dir_w = iso_w * (1.0 - dir_coherence) + aligned_w * dir_coherence;

                    let w = dir_w * (-(diff * diff) * local_inv).exp();
                    w_sum += w;
                    acc += w * sample;
                }
            }

            let filtered = acc / w_sum;
            let edge_damp = (1.0 - em) * (1.0 - dir_coherence) + (1.0 - em * 0.65) * dir_coherence;
            let alpha = (edge_damp * blend_cap * mctf_preserve).clamp(0.0, 1.0);
            row_out[x] = center * (1.0 - alpha) + filtered * alpha;
        }
    });

    out
}

/// Multi-radius gradfun/f3kdb-style deterministic debander using 4 orthogonal-rotated taps
/// at SplitMix64 distances in [8..20] pixels, strictly gated by low gradient thresholds + TPDF dither.
#[allow(clippy::too_many_arguments)]
fn multi_radius_deband(
    plane: &[f32],
    banding_risk_8x8: &[f32],
    edge_mask: Option<&[f32]>,
    b8_cols: usize,
    b8_rows: usize,
    width: usize,
    height: usize,
    frame_idx: u64,
    transfer: TransferCurve,
    source_repair: SourceRepairMode,
    max_norm: f32,
    is_chroma: bool,
) -> Vec<f32> {
    let force_all = matches!(source_repair, SourceRepairMode::Deband | SourceRepairMode::Full);
    if !force_all && source_repair != SourceRepairMode::Auto {
        return plane.to_vec();
    }

    let any_risk = force_all || banding_risk_8x8.iter().any(|&r| r > 0.35);
    if !any_risk || width < 8 || height < 8 {
        return plane.to_vec();
    }

    let base_thresh = if is_chroma {
        2.0f32
    } else if force_all {
        3.4f32
    } else {
        2.5f32
    };
    let tpdf_amp = if is_chroma {
        0.18f32
    } else if force_all {
        0.35f32
    } else {
        0.18f32 // Conservative TPDF in Auto mode to avoid disturbing clean 10-bit bokeh
    };

    let mut out = plane.to_vec();

    out.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        let by = (y / 8).min(b8_rows - 1);
        let row_off = y * width;

        for x in 0..width {
            let bx = (x / 8).min(b8_cols - 1);
            let risk = if banding_risk_8x8.is_empty() {
                1.0
            } else {
                banding_risk_8x8[by * b8_cols + bx]
            };
            if !force_all && risk <= 0.35 {
                continue;
            }

            let em = edge_mask.map(|m| m[row_off + x]).unwrap_or(0.0);
            if em > 0.30 {
                continue;
            }

            let center = plane[row_off + x];
            let hdr_w = if is_chroma {
                1.0
            } else {
                hdr_perceptual_scale(center, transfer).max(0.45)
            };
            let thresh = base_thresh / hdr_w;

            let h = splitmix64(
                frame_idx.wrapping_mul(0x517CC1B727220A95)
                    ^ ((y as u64) << 16)
                    ^ (x as u64)
                    ^ if is_chroma { 0xA5A5A5A5 } else { 0 },
            );
            let (dx, dy) = DEBAND_OFFSETS[(h & 63) as usize];

            let cx0 = (x as isize + dx).clamp(0, (width - 1) as isize) as usize;
            let cy0 = (y as isize + dy).clamp(0, (height - 1) as isize) as usize;
            let cx1 = (x as isize - dx).clamp(0, (width - 1) as isize) as usize;
            let cy1 = (y as isize - dy).clamp(0, (height - 1) as isize) as usize;
            let cx2 = (x as isize - dy).clamp(0, (width - 1) as isize) as usize;
            let cy2 = (y as isize + dx).clamp(0, (height - 1) as isize) as usize;
            let cx3 = (x as isize + dy).clamp(0, (width - 1) as isize) as usize;
            let cy3 = (y as isize - dx).clamp(0, (height - 1) as isize) as usize;

            let t0 = plane[cy0 * width + cx0];
            let t1 = plane[cy1 * width + cx1];
            let t2 = plane[cy2 * width + cx2];
            let t3 = plane[cy3 * width + cx3];

            let max_diff = (t0 - center)
                .abs()
                .max((t1 - center).abs())
                .max((t2 - center).abs())
                .max((t3 - center).abs());

            if max_diff < thresh {
                let ref_mean = 0.25 * (t0 + t1 + t2 + t3);
                if (ref_mean - center).abs() < thresh * 0.75 {
                    let ratio = max_diff / thresh;
                    let w = (1.0 - ratio * ratio).max(0.0) * (1.0 - em * 2.5).max(0.0);
                    let act_w = if force_all { w } else { w * risk };
                    let u1 = ((h >> 16) & 0xFF) as f32 / 255.0;
                    let u2 = ((h >> 24) & 0xFF) as f32 / 255.0;
                    let tpdf = (u1 - u2) * tpdf_amp;
                    row_out[x] = (center + (ref_mean - center) * act_w + tpdf * act_w).clamp(0.0, max_norm);
                }
            }
        }
    });

    out
}

fn interpolate_local_noise_var(profile_sy: &[(u8, u8)], mean_luma: f32) -> f32 {
    if profile_sy.is_empty() {
        return 0.0;
    }
    let sy_val = if mean_luma <= (profile_sy[0].0 as f32) {
        profile_sy[0].1 as f32
    } else if mean_luma >= (profile_sy[profile_sy.len() - 1].0 as f32) {
        profile_sy[profile_sy.len() - 1].1 as f32
    } else {
        let mut interp = profile_sy[0].1 as f32;
        for w in profile_sy.windows(2) {
            let x0 = w[0].0 as f32;
            let x1 = w[1].0 as f32;
            if mean_luma >= x0 && mean_luma <= x1 {
                let t = (mean_luma - x0) / (x1 - x0).max(1e-3);
                interp = (w[0].1 as f32) * (1.0 - t) + (w[1].1 as f32) * t;
                break;
            }
        }
        interp
    };
    let sigma_local = sy_val / 2.3;
    sigma_local * sigma_local
}

fn compute_banding_risk_8x8(
    plane: &[f32],
    width: usize,
    b8_cols: usize,
    b8_rows: usize,
    transfer: TransferCurve,
    source_repair: SourceRepairMode,
) -> Vec<f32> {
    let mut risks = Vec::with_capacity(b8_cols * b8_rows);
    let explicit_deband = matches!(source_repair, SourceRepairMode::Deband | SourceRepairMode::Full);
    let (l_min, l_max, var_limit) = match (transfer, explicit_deband) {
        (TransferCurve::Pq, true) => (14.0f32, 165.0f32, 6.5f32),
        (TransferCurve::Pq, false) => (14.0f32, 165.0f32, 2.4f32),
        (TransferCurve::Hlg, true) => (14.0f32, 160.0f32, 5.5f32),
        (TransferCurve::Hlg, false) => (14.0f32, 160.0f32, 2.0f32),
        (_, true) => (16.0f32, 140.0f32, 4.5f32),
        (_, false) => (16.0f32, 140.0f32, 1.65f32),
    };

    for by in 0..b8_rows {
        for bx in 0..b8_cols {
            let off = (by * 8) * width + (bx * 8);
            let mut sum = 0.0f32;
            let mut sq = 0.0f32;
            for r in 0..8 {
                let row = off + r * width;
                for c in 0..8 {
                    let p = plane[row + c];
                    sum += p;
                    sq += p * p;
                }
            }
            let mean = sum / 64.0;
            let var = ((sq / 64.0) - mean * mean).max(0.0);
            let risk = if var < var_limit && mean > l_min && mean < l_max {
                (1.0 - var / var_limit).clamp(0.0, 1.0)
            } else {
                0.0
            };
            risks.push(risk);
        }
    }
    risks
}

#[allow(clippy::too_many_arguments)]
pub fn denoise_and_degrain_frame(
    neighbors: &[Option<&YuvFrame>; 5],
    profile: &GrainProfile,
    frame_idx: u64,
    grain_retain_pct: f32,
    protect_lines: bool,
    denoise_strength: f32,
    detail_protect: f32,
    spatial_clamp: bool,
    transfer: TransferCurve,
    source_repair: SourceRepairMode,
    is_duplicate_frame: bool,
    fade_dc_offset: f32,
    fade_gain: f32,
    mctf_radius: u8,
) -> (YuvFrame, FramePriors) {
    let curr = neighbors[2].expect("Center frame t must exist");
    let w = curr.width;
    let h = curr.height;
    let bs = 16usize;
    let b8_cols = (w / 8).max(1);
    let b8_rows = (h / 8).max(1);
    let num_b8 = b8_cols * b8_rows;

    // Exact normalized ceiling for 8..16-bit full range (e.g. 255.75 in 10-bit)
    let max_norm = (((1u32 << curr.bit_depth.min(16)) - 1) as f32)
        / ((1u32 << curr.bit_depth.saturating_sub(8)) as f32);

    let y_spatial = if spatial_clamp && denoise_strength > 0.0 {
        spatial_impulse_clamp(&curr.y, w, h)
    } else {
        curr.y.clone()
    };

    let retain_weight = (grain_retain_pct / 100.0).clamp(0.0, 1.0);

    if denoise_strength <= 0.001 {
        let banding_risk = compute_banding_risk_8x8(&y_spatial, w, b8_cols, b8_rows, transfer, source_repair);
        let explicit_deband = matches!(source_repair, SourceRepairMode::Deband | SourceRepairMode::Full);
        let y_out = if explicit_deband {
            multi_radius_deband(
                &y_spatial,
                &banding_risk,
                None,
                b8_cols,
                b8_rows,
                w,
                h,
                frame_idx,
                transfer,
                source_repair,
                max_norm,
                false,
            )
        } else {
            y_spatial
        };

        let (u_out, v_out) = if explicit_deband && curr.subsampling != ChromaSubsampling::Gray && curr.chroma_width >= 8 && curr.chroma_height >= 8 {
            let cb_cols = (curr.chroma_width / 8).max(1);
            let cb_rows = (curr.chroma_height / 8).max(1);
            (
                multi_radius_deband(&curr.u, &[], None, cb_cols, cb_rows, curr.chroma_width, curr.chroma_height, frame_idx, transfer, source_repair, max_norm, true),
                multi_radius_deband(&curr.v, &[], None, cb_cols, cb_rows, curr.chroma_width, curr.chroma_height, frame_idx, transfer, source_repair, max_norm, true),
            )
        } else {
            (curr.u.clone(), curr.v.clone())
        };

        let priors = build_frame_priors(
            &y_out,
            w,
            b8_cols,
            b8_rows,
            num_b8,
            frame_idx,
            profile,
            vec![0.0; num_b8],
            banding_risk,
            retain_weight,
            is_duplicate_frame,
            fade_dc_offset,
            fade_gain,
        );
        let out_frame = YuvFrame {
            width: w,
            height: h,
            chroma_width: curr.chroma_width,
            chroma_height: curr.chroma_height,
            bit_depth: curr.bit_depth,
            subsampling: curr.subsampling,
            y: y_out,
            u: u_out,
            v: v_out,
        };
        return (out_frame, priors);
    }

    let pref = gaussian_prefilter_3x3(&y_spatial, w, h);

    let cdef_dirs: Vec<CdefDirection8x8> = (0..b8_rows)
        .into_par_iter()
        .flat_map(|by| {
            let mut row = Vec::with_capacity(b8_cols);
            for bx in 0..b8_cols {
                let off = (by * 8) * w + (bx * 8);
                row.push(cdef_find_dir_8x8(&pref[off..], w));
            }
            row
        })
        .collect();

    let edge_mask = if protect_lines && detail_protect > 0.0 {
        Some(compute_detail_protection_mask(
            &pref,
            w,
            h,
            detail_protect,
            profile.texture_complexity,
            transfer,
        ))
    } else {
        None
    };

    let neighbor_slots: &[usize] = if mctf_radius >= 2 { &[0, 1, 3, 4] } else { &[1, 3] };

    let mvs: Vec<Option<MotionField>> = if is_duplicate_frame {
        vec![None; neighbor_slots.len()]
    } else {
        neighbor_slots
            .par_iter()
            .map(|&slot| {
                neighbors[slot].map(|ref_frame| estimate_motion_field_yuv(curr, ref_frame, bs))
            })
            .collect()
    };

    let strength = denoise_strength.clamp(0.05, 3.0);
    let floor_unwanted = profile.unwanted_noise_sigma.max(0.55);
    let floor_total = (profile.unwanted_noise_sigma + profile.avg_sigma).max(1.25);

    let h_noise = ((floor_unwanted * 2.5 + (profile.blockiness - 1.0).max(0.0) * 1.8) * strength)
        .clamp(1.2, 12.0);
    let h_total = ((floor_total * 2.7) * strength).clamp(h_noise, 24.0);

    let inv_2h_noise = 1.0 / (2.0 * h_noise * h_noise);
    let inv_2h_total = 1.0 / (2.0 * h_total * h_total);
    let inv_2patch = 1.0 / (2.0 * (h_total * 2.5) * (h_total * 2.5));

    let (curr_mean, curr_std) = plane_mean_and_std(&curr.y);
    let neighbor_stats: Vec<(f32, f32)> = neighbor_slots
        .iter()
        .map(|&slot| {
            neighbors[slot]
                .map(|rf| plane_mean_and_std(&rf.y))
                .unwrap_or((curr_mean, curr_std))
        })
        .collect();

    let mut y_mctf = vec![0.0f32; w * h];
    let mut temp_weights = vec![if is_duplicate_frame { 1.0f32 } else { 0.0f32 }; w * h];

    if !is_duplicate_frame {
        y_mctf
            .par_chunks_mut(w)
            .zip(temp_weights.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (row_out, row_tw))| {
                let by = (y / bs).min((h / bs).saturating_sub(1));
                let row_off = y * w;

                for x in 0..w {
                    let c_val = y_spatial[row_off + x];
                    let bx = (x / bs).min((w / bs).saturating_sub(1));

                    let mut w_noise_sum = 1.0f32;
                    let mut acc_noise = c_val;

                    let mut w_total_sum = 1.0f32;
                    let mut acc_total = c_val;

                    for (mi, &slot) in neighbor_slots.iter().enumerate() {
                        if let (Some(ref_frame), Some(ref mf)) = (neighbors[slot], &mvs[mi]) {
                            let mv_idx = by * mf.cols + bx;
                            if mv_idx < mf.vectors.len() {
                                let mv = mf.vectors[mv_idx];
                                if mv.confidence > 0.08 {
                                    let fx = (x as f32) + mv.dx;
                                    let fy = (y as f32) + mv.dy;
                                    let (n_mean, n_std) = neighbor_stats[mi];
                                    let dc_delta = curr_mean - n_mean;
                                    let apply_fade = fade_dc_offset.abs() > 0.75 && dc_delta.abs() < 18.0;
                                    // Per-neighbor bidirectional fade gain: exact for both past (t-2,t-1) and future (t+1,t+2)
                                    let eff_gain = if apply_fade && n_std > 2.5 && curr_std > 2.5 {
                                        (curr_std / n_std).clamp(0.65, 1.55)
                                    } else {
                                        1.0
                                    };

                                    let map_fade = |s: f32| -> f32 {
                                        if apply_fade {
                                            (curr_mean + (s - n_mean) * eff_gain).clamp(0.0, max_norm)
                                        } else {
                                            s
                                        }
                                    };

                                    let sample = map_fade(sample_bilinear(&ref_frame.y, w, h, fx, fy));

                                    let patch_guard = if x > 0 && x + 1 < w {
                                        let sl = map_fade(sample_bilinear(&ref_frame.y, w, h, fx - 1.0, fy));
                                        let sr = map_fade(sample_bilinear(&ref_frame.y, w, h, fx + 1.0, fy));
                                        ((sl - y_spatial[row_off + x - 1]).abs()
                                            + (sr - y_spatial[row_off + x + 1]).abs())
                                            * 0.5
                                    } else {
                                        0.0
                                    };
                                    let occ_w = (-(patch_guard * patch_guard) * inv_2patch).exp();

                                    let diff = sample - c_val;
                                    let d2 = diff * diff;
                                    let temp_decay = if slot == 0 || slot == 4 { 0.70 } else { 1.0 };
                                    let base_w = mv.confidence * temp_decay * occ_w;

                                    let wn = base_w * (-d2 * inv_2h_noise).exp();
                                    w_noise_sum += wn;
                                    acc_noise += wn * sample;

                                    let wt = base_w * (-d2 * inv_2h_total).exp();
                                    w_total_sum += wt;
                                    acc_total += wt * sample;
                                }
                            }
                        }
                    }

                    row_tw[x] = (w_total_sum - 1.0).max(0.0);
                    let val_noise_clean = acc_noise / w_noise_sum;
                    let val_fully_clean = acc_total / w_total_sum;
                    let mut blended = val_fully_clean * (1.0 - retain_weight) + val_noise_clean * retain_weight;

                    if let Some(ref mask) = edge_mask {
                        let em = mask[row_off + x];
                        blended = blended * (1.0 - em) + c_val * em;
                    }

                    row_out[x] = blended;
                }
            });
    } else {
        y_mctf.copy_from_slice(&y_spatial);
    }

    let y_bilateral = adaptive_bilateral_deblock(
        &y_mctf,
        &temp_weights,
        edge_mask.as_deref(),
        &cdef_dirs,
        b8_cols,
        b8_rows,
        w,
        h,
        profile,
        strength,
        retain_weight,
        transfer,
        source_repair,
    );

    let banding_risk_8x8 = compute_banding_risk_8x8(&y_bilateral, w, b8_cols, b8_rows, transfer, source_repair);

    let y_final = multi_radius_deband(
        &y_bilateral,
        &banding_risk_8x8,
        edge_mask.as_deref(),
        b8_cols,
        b8_rows,
        w,
        h,
        frame_idx,
        transfer,
        source_repair,
        max_norm,
        false,
    );

    // Average all 64 edge_mask pixels per 8x8 block instead of single center pixel
    let denoise_alpha_8x8: Vec<f32> = (0..num_b8)
        .map(|i| {
            let bx = i % b8_cols;
            let by = i / b8_cols;
            let em_mean = if let Some(ref mask) = edge_mask {
                let mut acc = 0.0f32;
                let y0 = by * 8;
                let x0 = bx * 8;
                for r in 0..8 {
                    let row = (y0 + r) * w + x0;
                    for c in 0..8 {
                        acc += mask[row + c];
                    }
                }
                acc / 64.0
            } else {
                0.0
            };
            ((1.0 - em_mean) * (1.0 - retain_weight * 0.5) * strength.min(1.0)).clamp(0.0, 1.0)
        })
        .collect();

    let priors = build_frame_priors(
        &y_final,
        w,
        b8_cols,
        b8_rows,
        num_b8,
        frame_idx,
        profile,
        denoise_alpha_8x8,
        banding_risk_8x8,
        retain_weight,
        is_duplicate_frame,
        fade_dc_offset,
        fade_gain,
    );

    if curr.subsampling == ChromaSubsampling::Gray || curr.chroma_width == 0 || curr.chroma_height == 0 {
        let out_frame = YuvFrame {
            width: w,
            height: h,
            chroma_width: 0,
            chroma_height: 0,
            bit_depth: curr.bit_depth,
            subsampling: curr.subsampling,
            y: y_final,
            u: Vec::new(),
            v: Vec::new(),
        };
        return (out_frame, priors);
    }

    let cw = curr.chroma_width;
    let ch = curr.chroma_height;
    let (scale_x, scale_y) = match curr.subsampling {
        ChromaSubsampling::Gray => (0.0f32, 0.0f32),
        ChromaSubsampling::Yuv420 => (0.5f32, 0.5f32),
        ChromaSubsampling::Yuv422 => (0.5f32, 1.0f32),
        ChromaSubsampling::Yuv444 => (1.0f32, 1.0f32),
    };

    let clean_chroma = |curr_c: &[f32], get_plane: fn(&YuvFrame) -> &[f32]| -> Vec<f32> {
        if is_duplicate_frame {
            return curr_c.to_vec();
        }
        let mut c_out = vec![0.0f32; cw * ch];
        let h_chroma = (h_noise * 1.1).clamp(1.2, 8.0);
        let inv_2hc = 1.0 / (2.0 * h_chroma * h_chroma);

        c_out.par_chunks_mut(cw).enumerate().for_each(|(cy, row_out)| {
            let full_y = ((cy as f32) / scale_y) as usize;
            let by = (full_y / bs).min((h / bs).saturating_sub(1));
            let row_off = cy * cw;

            for cx in 0..cw {
                let c_val = curr_c[row_off + cx];
                let full_x = ((cx as f32) / scale_x) as usize;
                let bx = (full_x / bs).min((w / bs).saturating_sub(1));

                let mut w_sum = 1.0f32;
                let mut acc = c_val;

                for (mi, &slot) in neighbor_slots.iter().enumerate() {
                    if let (Some(ref_frame), Some(ref mf)) = (neighbors[slot], &mvs[mi]) {
                        let mv_idx = by * mf.cols + bx;
                        if mv_idx < mf.vectors.len() {
                            let mv = mf.vectors[mv_idx];
                            if mv.confidence > 0.12 {
                                let ref_c = get_plane(ref_frame);
                                let sample = sample_bilinear(
                                    ref_c,
                                    cw,
                                    ch,
                                    (cx as f32) + mv.dx * scale_x,
                                    (cy as f32) + mv.dy * scale_y,
                                );
                                let diff = sample - c_val;
                                let wt = mv.confidence * (-(diff * diff) * inv_2hc).exp();
                                w_sum += wt;
                                acc += wt * sample;
                            }
                        }
                    }
                }
                row_out[cx] = acc / w_sum;
            }
        });
        c_out
    };

    let (mut u_out, mut v_out) = rayon::join(
        || clean_chroma(&curr.u, |f| &f.u),
        || clean_chroma(&curr.v, |f| &f.v),
    );

    if matches!(source_repair, SourceRepairMode::Deband | SourceRepairMode::Full) && cw >= 8 && ch >= 8 {
        let cb_cols = cw / 8;
        let cb_rows = ch / 8;
        u_out = multi_radius_deband(&u_out, &[], None, cb_cols, cb_rows, cw, ch, frame_idx, transfer, source_repair, max_norm, true);
        v_out = multi_radius_deband(&v_out, &[], None, cb_cols, cb_rows, cw, ch, frame_idx, transfer, source_repair, max_norm, true);
    }

    let out_frame = YuvFrame {
        width: w,
        height: h,
        chroma_width: cw,
        chroma_height: ch,
        bit_depth: curr.bit_depth,
        subsampling: curr.subsampling,
        y: y_final,
        u: u_out,
        v: v_out,
    };

    (out_frame, priors)
}

#[allow(clippy::too_many_arguments)]
fn build_frame_priors(
    clean_y: &[f32],
    width: usize,
    b8_cols: usize,
    b8_rows: usize,
    num_b8: usize,
    frame_idx: u64,
    profile: &GrainProfile,
    denoise_alpha_8x8: Vec<f32>,
    source_banding_risk_8x8: Vec<f32>,
    retain_weight: f32,
    is_duplicate_frame: bool,
    fade_dc_offset: f32,
    fade_gain: f32,
) -> FramePriors {
    let mut clean_struct_var_8x8 = Vec::with_capacity(num_b8);
    let mut source_blockiness_8x8 = Vec::with_capacity(num_b8);

    for by in 0..b8_rows {
        let b16y = (by / 2).min(profile.block_rows_16.saturating_sub(1));
        for bx in 0..b8_cols {
            let b16x = (bx / 2).min(profile.block_cols_16.saturating_sub(1));
            let blk_idx = b16y * profile.block_cols_16 + b16x;
            let local_blockiness = profile
                .blockiness_map_16x16
                .get(blk_idx)
                .copied()
                .unwrap_or(profile.blockiness);
            source_blockiness_8x8.push(local_blockiness);

            let off = (by * 8) * width + (bx * 8);
            let mut sum = 0.0f32;
            let mut sq = 0.0f32;
            for r in 0..8 {
                let row = off + r * width;
                for c in 0..8 {
                    let p = clean_y[row + c];
                    sum += p;
                    sq += p * p;
                }
            }
            let mean = sum / 64.0;
            let var = ((sq / 64.0) - mean * mean).max(0.0);
            let local_noise_var = interpolate_local_noise_var(&profile.profile_sy, mean);
            clean_struct_var_8x8.push((var - local_noise_var * retain_weight).max(0.0));
        }
    }

    FramePriors {
        frame_idx,
        clean_struct_var_8x8,
        source_blockiness_8x8,
        source_banding_risk_8x8,
        denoise_alpha_8x8,
        grain_retain_8x8: vec![retain_weight; num_b8],
        is_duplicate_frame,
        fade_dc_offset,
        fade_gain,
    }
}
