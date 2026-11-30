use crate::daala::{cdef_find_dir_8x8, daala_dist_8x8, CdefDirection8x8};
use crate::motion::{estimate_motion_field_yuv, sample_bilinear};
use crate::types::{
    ChromaSubsampling, FramePriors, GrainProfile, MotionField, SourceRepairMode, TransferCurve,
    YuvFrame,
};
use rayon::prelude::*;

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

fn compute_detail_protection_mask(
    plane: &[f32],
    width: usize,
    height: usize,
    detail_protect: f32,
    texture_complexity: f32,
) -> Vec<f32> {
    let mut mask = vec![0.0f32; width * height];
    if width < 3 || height < 3 || detail_protect <= 0.0 {
        return mask;
    }

    let auto_protect = detail_protect * (1.0 + (texture_complexity - 1.5).max(0.0) * 0.15);
    let edge_floor = (5.0 / auto_protect.max(0.1)).clamp(1.5, 15.0);
    let edge_span = (8.0 / auto_protect.max(0.1)).clamp(3.0, 20.0);

    mask.par_chunks_mut(width).enumerate().for_each(|(y, row_out)| {
        if y == 0 || y == height - 1 {
            return;
        }
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;

        for x in 1..width - 1 {
            let p00 = plane[r0 + x - 1];
            let p01 = plane[r0 + x];
            let p02 = plane[r0 + x + 1];
            let p10 = plane[r1 + x - 1];
            let p12 = plane[r1 + x + 1];
            let p20 = plane[r2 + x - 1];
            let p21 = plane[r2 + x];
            let p22 = plane[r2 + x + 1];

            let gx = -3.0 * p00 + 3.0 * p02 - 10.0 * p10 + 10.0 * p12 - 3.0 * p20 + 3.0 * p22;
            let gy = -3.0 * p00 - 10.0 * p01 - 3.0 * p02 + 3.0 * p20 + 10.0 * p21 + 3.0 * p22;
            let mag = (gx.abs() + gy.abs()) / 32.0;

            row_out[x] = ((mag - edge_floor) / edge_span).clamp(0.0, 1.0);
        }
    });

    mask
}

/// Angle-guided 5x5 directional bilateral + selective 8x8 DCT deblocker + debanding pass.
/// Follows Daala's CDEF 8-angle orientation so ink lines & hair remain sharp while frozen noise clears.
fn directional_bilateral_deblock(
    plane: &[f32],
    edge_mask: Option<&[f32]>,
    cdef_dirs: &[CdefDirection8x8],
    b8_cols: usize,
    b8_rows: usize,
    width: usize,
    height: usize,
    profile: &GrainProfile,
    denoise_strength: f32,
    retain_weight: f32,
    source_repair: SourceRepairMode,
) -> Vec<f32> {
    let mut out = plane.to_vec();
    if width < 5 || height < 5 || denoise_strength <= 0.001 {
        return out;
    }

    let base_sigma = (profile.unwanted_noise_sigma * 1.45 * denoise_strength).clamp(0.4, 5.5);
    let enable_deblock = match source_repair {
        SourceRepairMode::Off | SourceRepairMode::Deband => false,
        SourceRepairMode::Deblock | SourceRepairMode::Full => true,
        SourceRepairMode::Auto => profile.blockiness > 1.50,
    };
    let enable_deband = matches!(source_repair, SourceRepairMode::Deband | SourceRepairMode::Full);

    let inv_2s2 = 1.0 / (2.0 * base_sigma * base_sigma);
    let blend_cap = (1.0 - retain_weight * 0.65).clamp(0.25, 1.0);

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

            // Allow gentle directional smoothing along CDEF edges, block strictly across edges
            let is_strong_dir = cdir.dir_var > 10.0;
            if em > 0.88 && !is_strong_dir {
                continue;
            }

            let center = plane[row_off + x];
            let on_x_bound = enable_deblock && (x % 8 == 0 || x % 8 == 7);
            let local_inv = if on_x_bound || on_y_bound {
                inv_2s2 * 0.45
            } else if enable_deband && em < 0.15 {
                inv_2s2 * 0.65
            } else {
                inv_2s2
            };

            let (tx, ty) = cdir.tangent;
            let mut w_sum = 1.0f32;
            let mut acc = center;

            for dy in -2isize..=2 {
                let ny = (y as isize + dy) as usize;
                let nrow = ny * width;
                for dx in -2isize..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x as isize + dx) as usize;
                    let sample = plane[nrow + nx];
                    let diff = sample - center;

                    // Directional weight: strongly prefer samples aligned along CDEF tangent when edge is coherent
                    let dir_w = if is_strong_dir {
                        let dist_perp = (-(dx as f32) * ty + (dy as f32) * tx).abs();
                        if dist_perp <= 0.75 { 1.0 } else { 0.08 }
                    } else if dx.abs() <= 1 && dy.abs() <= 1 {
                        0.85
                    } else {
                        0.35
                    };

                    let w = dir_w * (-(diff * diff) * local_inv).exp();
                    w_sum += w;
                    acc += w * sample;
                }
            }

            let filtered = acc / w_sum;
            let edge_damp = if is_strong_dir { (1.0 - em * 0.5).max(0.25) } else { 1.0 - em };
            let alpha = edge_damp * blend_cap;
            row_out[x] = center * (1.0 - alpha) + filtered * alpha;
        }
    });

    out
}

/// Executes Daala CDEF-guided MCTF, directional bilateral deblocking, perceptual daala_dist
/// brake against over-smoothing, and emits Prometheus Invariant I `FramePriors`.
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
) -> (YuvFrame, FramePriors) {
    let curr = neighbors[2].expect("Center frame t must exist");
    let w = curr.width;
    let h = curr.height;
    let bs = 16usize;
    let b8_cols = (w / 8).max(1);
    let b8_rows = (h / 8).max(1);
    let num_b8 = b8_cols * b8_rows;

    // 1. Compute 8x8 Daala CDEF directions across source frame
    let cdef_dirs: Vec<CdefDirection8x8> = (0..b8_rows)
        .into_par_iter()
        .flat_map(|by| {
            let mut row = Vec::with_capacity(b8_cols);
            for bx in 0..b8_cols {
                let off = (by * 8) * w + (bx * 8);
                row.push(cdef_find_dir_8x8(&curr.y[off..], w));
            }
            row
        })
        .collect();

    let y_spatial = if spatial_clamp && denoise_strength > 0.0 {
        spatial_impulse_clamp(&curr.y, w, h)
    } else {
        curr.y.clone()
    };

    let retain_weight = (grain_retain_pct / 100.0).clamp(0.0, 1.0);

    if denoise_strength <= 0.001 {
        let priors = build_frame_priors(
            &curr.y,
            &y_spatial,
            w,
            b8_cols,
            b8_rows,
            num_b8,
            frame_idx,
            profile,
            vec![0.0; num_b8],
            retain_weight,
            is_duplicate_frame,
            fade_dc_offset,
        );
        let out_frame = YuvFrame {
            width: w,
            height: h,
            chroma_width: curr.chroma_width,
            chroma_height: curr.chroma_height,
            bit_depth: curr.bit_depth,
            subsampling: curr.subsampling,
            y: y_spatial,
            u: curr.u.clone(),
            v: curr.v.clone(),
        };
        return (out_frame, priors);
    }

    // 2. Chroma-aware (`mc-use-chroma`) hierarchical motion estimation
    let mvs: Vec<Option<MotionField>> = if is_duplicate_frame {
        vec![None, None, None, None]
    } else {
        [0usize, 1, 3, 4]
            .par_iter()
            .map(|&slot| {
                neighbors[slot].map(|ref_frame| estimate_motion_field_yuv(curr, ref_frame, bs))
            })
            .collect()
    };

    let edge_mask = if protect_lines && detail_protect > 0.0 {
        Some(compute_detail_protection_mask(
            &y_spatial,
            w,
            h,
            detail_protect,
            profile.texture_complexity,
        ))
    } else {
        None
    };

    let strength = denoise_strength.clamp(0.05, 3.0);
    let h_noise = ((profile.unwanted_noise_sigma * 2.4 + (profile.blockiness - 1.0).max(0.0) * 1.8)
        * strength)
        .clamp(0.8, 12.0);
    let h_total = (((profile.unwanted_noise_sigma + profile.avg_sigma) * 2.6) * strength)
        .clamp(h_noise, 24.0);

    let inv_2h_noise = 1.0 / (2.0 * h_noise * h_noise);
    let inv_2h_total = 1.0 / (2.0 * h_total * h_total);

    let neighbor_slots = [0usize, 1, 3, 4];
    let neighbor_means: [f32; 4] = [0usize, 1, 3, 4].map(|slot| {
        neighbors[slot]
            .map(|rf| rf.y.iter().sum::<f32>() / (rf.y.len().max(1) as f32))
            .unwrap_or(profile.mean_luma)
    });

    let mut y_mctf = vec![0.0f32; w * h];
    if !is_duplicate_frame {
        y_mctf.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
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
                            if mv.confidence > 0.15 {
                                let fx = (x as f32) + mv.dx;
                                let fy = (y as f32) + mv.dy;
                                // Compensate global fade DC offset so fades denoise cleanly
                                let fade_shift = if fade_dc_offset.abs() > 0.75 {
                                    profile.mean_luma - neighbor_means[mi]
                                } else {
                                    0.0
                                };
                                let sample = (sample_bilinear(&ref_frame.y, w, h, fx, fy) + fade_shift)
                                    .clamp(0.0, 255.0);

                                let patch_guard = if x > 0 && x + 1 < w {
                                    let sl = (sample_bilinear(&ref_frame.y, w, h, fx - 1.0, fy) + fade_shift)
                                        .clamp(0.0, 255.0);
                                    let sr = (sample_bilinear(&ref_frame.y, w, h, fx + 1.0, fy) + fade_shift)
                                        .clamp(0.0, 255.0);
                                    ((sl - y_spatial[row_off + x - 1]).abs()
                                        + (sr - y_spatial[row_off + x + 1]).abs())
                                        * 0.5
                                } else {
                                    0.0
                                };

                                if patch_guard > h_total * 2.4 {
                                    continue;
                                }

                                let diff = sample - c_val;
                                let d2 = diff * diff;
                                let temp_decay = if slot == 0 || slot == 4 { 0.70 } else { 1.0 };

                                let wn = mv.confidence * temp_decay * (-d2 * inv_2h_noise).exp();
                                w_noise_sum += wn;
                                acc_noise += wn * sample;

                                let wt = mv.confidence * temp_decay * (-d2 * inv_2h_total).exp();
                                w_total_sum += wt;
                                acc_total += wt * sample;
                            }
                        }
                    }
                }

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

    // 3. Angle-guided directional bilateral & selective 8x8 DCT deblocker
    let y_cand = if profile.unwanted_noise_sigma > 0.20
        || profile.blockiness > 1.45
        || is_duplicate_frame
        || matches!(source_repair, SourceRepairMode::Deblock | SourceRepairMode::Deband | SourceRepairMode::Full)
    {
        directional_bilateral_deblock(
            &y_mctf,
            edge_mask.as_deref(),
            &cdef_dirs,
            b8_cols,
            b8_rows,
            w,
            h,
            profile,
            strength,
            retain_weight,
            source_repair,
        )
    } else {
        y_mctf
    };

    // 4. Perceptual daala_dist Brake: prevent over-smoothing structural details in 8x8 blocks
    let mut y_final = y_cand.clone();
    let tau_detail = (220.0 * detail_protect.max(0.25)) + (profile.avg_sigma * profile.avg_sigma * 90.0);

    let block_alphas: Vec<f32> = (0..b8_rows)
        .into_par_iter()
        .flat_map(|by| {
            let mut alphas = Vec::with_capacity(b8_cols);
            for bx in 0..b8_cols {
                let off = (by * 8) * w + (bx * 8);
                let (d_dist, var_s, var_d) = daala_dist_8x8(&curr.y[off..], w, &y_cand[off..], w, transfer);

                // Compute brake attenuation if structural contrast drop causes high daala_dist
                let contrast_drop = (var_s - var_d).max(0.0);
                let brake = if d_dist > tau_detail && contrast_drop > 4.0 {
                    (tau_detail / d_dist).clamp(0.25, 1.0)
                } else {
                    1.0
                };
                alphas.push(brake);
            }
            alphas
        })
        .collect();

    // Apply brake blend back into y_final where structural contrast loss was flagged
    y_final.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        let by = (y / 8).min(b8_rows - 1);
        let row_off = y * w;
        for x in 0..w {
            let bx = (x / 8).min(b8_cols - 1);
            let brake = block_alphas[by * b8_cols + bx];
            if brake < 0.99 {
                let orig = y_spatial[row_off + x];
                let clean = row_out[x];
                row_out[x] = orig + (clean - orig) * brake;
            }
        }
    });

    let denoise_alpha_8x8: Vec<f32> = block_alphas
        .iter()
        .map(|&brake| (brake * (1.0 - retain_weight * 0.5) * strength.min(1.0)).clamp(0.0, 1.0))
        .collect();

    let priors = build_frame_priors(
        &curr.y,
        &y_final,
        w,
        b8_cols,
        b8_rows,
        num_b8,
        frame_idx,
        profile,
        denoise_alpha_8x8,
        retain_weight,
        is_duplicate_frame,
        fade_dc_offset,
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
                            if mv.confidence > 0.20 {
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

    let (u_out, v_out) = rayon::join(
        || clean_chroma(&curr.u, |f| &f.u),
        || clean_chroma(&curr.v, |f| &f.v),
    );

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
    _raw_y: &[f32],
    clean_y: &[f32],
    width: usize,
    b8_cols: usize,
    b8_rows: usize,
    num_b8: usize,
    frame_idx: u64,
    profile: &GrainProfile,
    denoise_alpha_8x8: Vec<f32>,
    retain_weight: f32,
    is_duplicate_frame: bool,
    fade_dc_offset: f32,
) -> FramePriors {
    let mut clean_struct_var_8x8 = Vec::with_capacity(num_b8);
    let mut source_banding_risk_8x8 = Vec::with_capacity(num_b8);
    let noise_var = profile.avg_sigma * profile.avg_sigma;

    for by in 0..b8_rows {
        for bx in 0..b8_cols {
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
            clean_struct_var_8x8.push((var - noise_var * retain_weight).max(0.0));
            // Smooth gradients in dark-to-mid luma carry highest 8/10-bit banding risk
            let banding_risk = if var < 4.5 && mean > 16.0 && mean < 140.0 {
                (1.0 - var / 4.5).clamp(0.0, 1.0)
            } else {
                0.0
            };
            source_banding_risk_8x8.push(banding_risk);
        }
    }

    FramePriors {
        frame_idx,
        clean_struct_var_8x8,
        source_blockiness_8x8: vec![profile.blockiness; num_b8],
        source_banding_risk_8x8,
        denoise_alpha_8x8,
        grain_retain_8x8: vec![retain_weight; num_b8],
        is_duplicate_frame,
        fade_dc_offset,
    }
}
