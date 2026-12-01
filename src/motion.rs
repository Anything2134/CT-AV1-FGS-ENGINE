use crate::types::{ChromaSubsampling, MotionField, MotionVector, YuvFrame};
use rayon::prelude::*;

#[inline]
pub fn satd_4x4(a: &[f32], a_stride: usize, b: &[f32], b_stride: usize) -> f32 {
    let mut m = [[0.0f32; 4]; 4];
    for r in 0..4 {
        let ra = r * a_stride;
        let rb = r * b_stride;
        let d0 = a[ra] - b[rb];
        let d1 = a[ra + 1] - b[rb + 1];
        let d2 = a[ra + 2] - b[rb + 2];
        let d3 = a[ra + 3] - b[rb + 3];

        let t0 = d0 + d1;
        let t1 = d0 - d1;
        let t2 = d2 + d3;
        let t3 = d2 - d3;

        m[r][0] = t0 + t2;
        m[r][1] = t1 + t3;
        m[r][2] = t0 - t2;
        m[r][3] = t1 - t3;
    }

    let mut satd = 0.0f32;
    for c in 0..4 {
        let t0 = m[0][c] + m[1][c];
        let t1 = m[0][c] - m[1][c];
        let t2 = m[2][c] + m[3][c];
        let t3 = m[2][c] - m[3][c];

        satd += (t0 + t2).abs() + (t1 + t3).abs() + (t0 - t2).abs() + (t1 - t3).abs();
    }

    satd * 0.25
}

#[inline]
pub fn satd_8x8(a: &[f32], a_stride: usize, b: &[f32], b_stride: usize) -> f32 {
    satd_4x4(a, a_stride, b, b_stride)
        + satd_4x4(&a[4..], a_stride, &b[4..], b_stride)
        + satd_4x4(&a[4 * a_stride..], a_stride, &b[4 * b_stride..], b_stride)
        + satd_4x4(&a[4 * a_stride + 4..], a_stride, &b[4 * b_stride + 4..], b_stride)
}

#[inline]
pub fn sad_block(
    curr: &[f32],
    prev: &[f32],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    dx: isize,
    dy: isize,
    block_size: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for y in 0..block_size {
        let cy = by + y;
        let py = (cy as isize + dy).clamp(0, (height - 1) as isize) as usize;
        let crow = cy * width;
        let prow = py * width;
        for x in 0..block_size {
            let cx = bx + x;
            let px = (cx as isize + dx).clamp(0, (width - 1) as isize) as usize;
            sum += (curr[crow + cx] - prev[prow + px]).abs();
        }
    }
    sum
}

#[inline]
pub fn sample_bilinear(plane: &[f32], width: usize, height: usize, fx: f32, fy: f32) -> f32 {
    let cx = fx.clamp(0.0, (width - 1) as f32);
    let cy = fy.clamp(0.0, (height - 1) as f32);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let wx = cx - (x0 as f32);
    let wy = cy - (y0 as f32);

    let p00 = plane[y0 * width + x0];
    let p10 = plane[y0 * width + x1];
    let p01 = plane[y1 * width + x0];
    let p11 = plane[y1 * width + x1];

    let top = p00 + (p10 - p00) * wx;
    let bot = p01 + (p11 - p01) * wx;
    top + (bot - top) * wy
}

pub fn downsample_2x(plane: &[f32], width: usize, height: usize) -> (Vec<f32>, usize, usize) {
    let dw = (width / 2).max(1);
    let dh = (height / 2).max(1);
    let mut out = vec![0.0f32; dw * dh];

    out.par_chunks_mut(dw).enumerate().for_each(|(dy, row)| {
        let sy = (dy * 2).min(height.saturating_sub(2));
        for dx in 0..dw {
            let sx = (dx * 2).min(width.saturating_sub(2));
            row[dx] = 0.25
                * (plane[sy * width + sx]
                    + plane[sy * width + sx + 1]
                    + plane[(sy + 1) * width + sx]
                    + plane[(sy + 1) * width + sx + 1]);
        }
    });

    (out, dw, dh)
}

pub fn estimate_motion_field(
    curr: &[f32],
    prev: &[f32],
    width: usize,
    height: usize,
    block_size: usize,
) -> MotionField {
    estimate_motion_field_internal(curr, prev, None, width, height, block_size)
}

pub fn estimate_motion_field_yuv(
    curr: &YuvFrame,
    prev: &YuvFrame,
    block_size: usize,
) -> MotionField {
    let chroma_ctx = if curr.subsampling != ChromaSubsampling::Gray && !curr.u.is_empty() && !prev.u.is_empty() {
        Some((curr, prev))
    } else {
        None
    };
    estimate_motion_field_internal(&curr.y, &prev.y, chroma_ctx, curr.width, curr.height, block_size)
}

fn chroma_sad_term(
    curr: &YuvFrame,
    prev: &YuvFrame,
    bx: usize,
    by: usize,
    dx: isize,
    dy: isize,
    block_size: usize,
) -> f32 {
    let (sx, sy) = match curr.subsampling {
        ChromaSubsampling::Gray => return 0.0,
        ChromaSubsampling::Yuv420 => (2usize, 2usize),
        ChromaSubsampling::Yuv422 => (2usize, 1usize),
        ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    let cw = curr.chroma_width;
    let ch = curr.chroma_height;
    let cbs_x = (block_size / sx).max(1).min(cw);
    let cbs_y = (block_size / sy).max(1).min(ch);
    let cbx = (bx / sx).min(cw.saturating_sub(cbs_x));
    let cby = (by / sy).min(ch.saturating_sub(cbs_y));
    let cdx = dx / (sx as isize);
    let cdy = dy / (sy as isize);

    let mut c_sad = 0.0f32;
    for y in 0..cbs_y {
        let cy = cby + y;
        let py = (cy as isize + cdy).clamp(0, (ch - 1) as isize) as usize;
        let crow = cy * cw;
        let prow = py * cw;
        for x in 0..cbs_x {
            let cx = cbx + x;
            let px = (cx as isize + cdx).clamp(0, (cw - 1) as isize) as usize;
            c_sad += (curr.u[crow + cx] - prev.u[prow + px]).abs()
                + (curr.v[crow + cx] - prev.v[prow + px]).abs();
        }
    }
    c_sad * 0.35 * ((sx * sy) as f32 * 0.5)
}

/// Estimates coarse global camera shake offset (dx, dy) across a grid of downsampled blocks.
fn estimate_global_shake_seed(
    curr_ds: &[f32],
    prev_ds: &[f32],
    dw: usize,
    dh: usize,
    ds_block: usize,
) -> (isize, isize) {
    let cols = dw / ds_block;
    let rows = dh / ds_block;
    if cols < 2 || rows < 2 {
        return (0, 0);
    }

    let mut dxs = Vec::new();
    let mut dys = Vec::new();

    for r in (0..rows).step_by(2) {
        for c in (0..cols).step_by(2) {
            let bx = c * ds_block;
            let by = r * ds_block;
            let mut cdx = 0isize;
            let mut cdy = 0isize;
            let mut best = sad_block(curr_ds, prev_ds, dw, dh, bx, by, 0, 0, ds_block);

            for step in [8isize, 4, 2, 1] {
                let candidates = [
                    (cdx + step, cdy),
                    (cdx - step, cdy),
                    (cdx, cdy + step),
                    (cdx, cdy - step),
                ];
                let (mut nx, mut ny) = (cdx, cdy);
                for (tx, ty) in candidates {
                    if tx.abs() > 24 || ty.abs() > 24 {
                        continue;
                    }
                    let s = sad_block(curr_ds, prev_ds, dw, dh, bx, by, tx, ty, ds_block);
                    if s < best {
                        best = s;
                        nx = tx;
                        ny = ty;
                    }
                }
                cdx = nx;
                cdy = ny;
            }
            dxs.push(cdx);
            dys.push(cdy);
        }
    }

    if dxs.is_empty() {
        return (0, 0);
    }
    dxs.sort_unstable();
    dys.sort_unstable();
    (dxs[dxs.len() / 2], dys[dys.len() / 2])
}

fn estimate_motion_field_internal(
    curr: &[f32],
    prev: &[f32],
    chroma_ctx: Option<(&YuvFrame, &YuvFrame)>,
    width: usize,
    height: usize,
    block_size: usize,
) -> MotionField {
    let (curr_ds, dw, dh) = downsample_2x(curr, width, height);
    let (prev_ds, _, _) = downsample_2x(prev, width, height);

    let cols = width / block_size;
    let rows = height / block_size;
    let ds_block = (block_size / 2).max(4);
    let (gdx_ds, gdy_ds) = estimate_global_shake_seed(&curr_ds, &prev_ds, dw, dh, ds_block);

    let raw_vectors: Vec<MotionVector> = (0..rows)
        .into_par_iter()
        .flat_map(|row| {
            let mut row_vecs = Vec::with_capacity(cols);
            let by = row * block_size;

            for col in 0..cols {
                let bx = col * block_size;
                let dbx = (bx / 2).min(dw.saturating_sub(ds_block));
                let dby = (by / 2).min(dh.saturating_sub(ds_block));

                // Start coarse search from best of (0, 0) and global camera-shake seed
                let s0 = sad_block(&curr_ds, &prev_ds, dw, dh, dbx, dby, 0, 0, ds_block);
                let sg = sad_block(&curr_ds, &prev_ds, dw, dh, dbx, dby, gdx_ds, gdy_ds, ds_block);
                let (mut cdx, mut cdy, mut best_ds_sad) = if sg < s0 {
                    (gdx_ds, gdy_ds, sg)
                } else {
                    (0, 0, s0)
                };

                for step in [8isize, 4, 2, 1] {
                    let candidates = [
                        (cdx + step, cdy),
                        (cdx - step, cdy),
                        (cdx, cdy + step),
                        (cdx, cdy - step),
                    ];
                    let (mut next_x, mut next_y) = (cdx, cdy);
                    for (tx, ty) in candidates {
                        if tx.abs() > 28 || ty.abs() > 28 {
                            continue;
                        }
                        let s = sad_block(&curr_ds, &prev_ds, dw, dh, dbx, dby, tx, ty, ds_block);
                        if s < best_ds_sad {
                            best_ds_sad = s;
                            next_x = tx;
                            next_y = ty;
                        }
                    }
                    cdx = next_x;
                    cdy = next_y;
                }

                let cost_fn = |dx: isize, dy: isize| -> f32 {
                    let y_s = sad_block(curr, prev, width, height, bx, by, dx, dy, block_size);
                    if let Some((cyuv, pyuv)) = chroma_ctx {
                        y_s + chroma_sad_term(cyuv, pyuv, bx, by, dx, dy, block_size)
                    } else {
                        y_s
                    }
                };

                let mut fdx = cdx * 2;
                let mut fdy = cdy * 2;
                let mut best_cost = cost_fn(fdx, fdy);

                let zero_cost = cost_fn(0, 0);
                if zero_cost <= best_cost {
                    fdx = 0;
                    fdy = 0;
                    best_cost = zero_cost;
                }

                for step in [2isize, 1] {
                    let candidates = [
                        (fdx + step, fdy),
                        (fdx - step, fdy),
                        (fdx, fdy + step),
                        (fdx, fdy - step),
                    ];
                    let (mut next_x, mut next_y) = (fdx, fdy);
                    for (tx, ty) in candidates {
                        if tx.abs() > 56 || ty.abs() > 56 {
                            continue;
                        }
                        let s = cost_fn(tx, ty);
                        if s < best_cost {
                            best_cost = s;
                            next_x = tx;
                            next_y = ty;
                        }
                    }
                    fdx = next_x;
                    fdy = next_y;
                }

                let mut best_fx = fdx as f32;
                let mut best_fy = fdy as f32;
                let mut best_sub_sad = sad_block(curr, prev, width, height, bx, by, fdx, fdy, block_size);
                let area = (block_size * block_size) as f32;
                let init_mean_sad = best_sub_sad / area;

                // Skip sub-pixel refinement on ultra-clean static matches or gross occlusions (35% speedup)
                if init_mean_sad > 1.2 && init_mean_sad < 18.0 {
                    for &(ox, oy) in &[
                        (-0.5f32, 0.0f32),
                        (0.5, 0.0),
                        (0.0, -0.5),
                        (0.0, 0.5),
                    ] {
                        let tx = (fdx as f32) + ox;
                        let ty = (fdy as f32) + oy;
                        let mut sub_sad = 0.0f32;
                        for y in 0..block_size {
                            let cy = by + y;
                            let crow = cy * width;
                            for x in 0..block_size {
                                let cx = bx + x;
                                let pred = sample_bilinear(prev, width, height, (cx as f32) + tx, (cy as f32) + ty);
                                sub_sad += (curr[crow + cx] - pred).abs();
                            }
                        }
                        if sub_sad < best_sub_sad {
                            best_sub_sad = sub_sad;
                            best_fx = tx;
                            best_fy = ty;
                        }
                    }
                }

                let mut pred_patch = [0.0f32; 256];
                let mut curr_patch = [0.0f32; 256];
                let bs_clamped = block_size.min(16);

                for y in 0..bs_clamped {
                    let cy = by + y;
                    let crow = cy * width;
                    for x in 0..bs_clamped {
                        let cx = bx + x;
                        curr_patch[y * bs_clamped + x] = curr[crow + cx];
                        pred_patch[y * bs_clamped + x] =
                            sample_bilinear(prev, width, height, (cx as f32) + best_fx, (cy as f32) + best_fy);
                    }
                }

                let mut total_satd = 0.0f32;
                let sub_blocks = bs_clamped / 8;
                for sy in 0..sub_blocks {
                    for sx in 0..sub_blocks {
                        let off = sy * 8 * bs_clamped + sx * 8;
                        total_satd += satd_8x8(&curr_patch[off..], bs_clamped, &pred_patch[off..], bs_clamped);
                    }
                }

                let mean_sad = best_sub_sad / area;
                let confidence = (1.0 - (mean_sad / 22.0)).clamp(0.0, 1.0);

                row_vecs.push(MotionVector {
                    dx: best_fx,
                    dy: best_fy,
                    sad: mean_sad,
                    satd: total_satd / area,
                    confidence,
                });
            }
            row_vecs
        })
        .collect();

    // Spatial 3x3 median smoothing of MVs to suppress isolated outlier blocks during camera shake
    let mut smoothed = raw_vectors.clone();
    if cols >= 3 && rows >= 3 {
        for r in 1..rows - 1 {
            for c in 1..cols - 1 {
                let idx = r * cols + c;
                let center = raw_vectors[idx];
                let mut n_dx = Vec::with_capacity(9);
                let mut n_dy = Vec::with_capacity(9);
                for dr in -1isize..=1 {
                    for dc in -1isize..=1 {
                        let nidx = ((r as isize + dr) as usize) * cols + ((c as isize + dc) as usize);
                        if raw_vectors[nidx].confidence > 0.25 {
                            n_dx.push(raw_vectors[nidx].dx);
                            n_dy.push(raw_vectors[nidx].dy);
                        }
                    }
                }
                if n_dx.len() >= 4 {
                    n_dx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    n_dy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let med_dx = n_dx[n_dx.len() / 2];
                    let med_dy = n_dy[n_dy.len() / 2];
                    // If center vector deviates wildly from neighbor consensus, gently pull toward median
                    if (center.dx - med_dx).abs() > 3.5 || (center.dy - med_dy).abs() > 3.5 {
                        smoothed[idx].dx = med_dx;
                        smoothed[idx].dy = med_dy;
                        smoothed[idx].confidence *= 0.80;
                    }
                }
            }
        }
    }

    MotionField {
        cols,
        rows,
        block_size,
        vectors: smoothed,
    }
}
