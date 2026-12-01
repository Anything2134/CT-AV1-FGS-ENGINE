use crate::types::TransferCurve;

/// Result of Daala's 8-direction 8x8 CDEF directional search.
#[derive(Clone, Copy, Debug, Default)]
pub struct CdefDirection8x8 {
    /// Dominant direction index in 0..8 (0=45°, 1=26.6°, 2=0° horiz, 3=-26.6°,
    /// 4=-45°, 5=-63.4°, 6=90° vert, 7=63.4°).
    #[allow(dead_code)]
    pub dir: u8,
    /// Directional variance contrast (high on sharp lines/edges, ~0 on isotropic grain).
    pub dir_var: f32,
    /// Unit tangent vector (tx, ty) along the dominant orientation.
    pub tangent: (f32, f32),
}

const DIR_TANGENTS: [(f32, f32); 8] = [
    (0.70710677, -0.70710677), // 0: 45 deg
    (0.89442719, -0.44721360), // 1: 26.6 deg
    (1.0, 0.0),                // 2: 0 deg (horizontal)
    (0.89442719, 0.44721360),  // 3: -26.6 deg
    (0.70710677, 0.70710677),  // 4: -45 deg
    (0.44721360, 0.89442719),  // 5: -63.4 deg
    (0.0, 1.0),                // 6: 90 deg (vertical)
    (-0.44721360, 0.89442719), // 7: 63.4 deg
];

/// Clean-room implementation of Daala's 8-angle 8x8 directional variance finder.
/// Distinguishes coherent directional lines/edges from isotropic film grain.
pub fn cdef_find_dir_8x8(block: &[f32], stride: usize) -> CdefDirection8x8 {
    let mut sum = 0.0f32;
    for r in 0..8 {
        let row = r * stride;
        for c in 0..8 {
            sum += block[row + c];
        }
    }
    let mean = sum / 64.0;

    let mut cost = [0.0f32; 8];
    let mut partial = [[0.0f32; 15]; 8];
    let mut counts = [[0u8; 15]; 8];

    for r in 0..8 {
        let row = r * stride;
        for c in 0..8 {
            let v = block[row + c] - mean;

            let k0 = r + c;
            partial[0][k0] += v;
            counts[0][k0] += 1;

            let k1 = r + (c >> 1);
            partial[1][k1] += v;
            counts[1][k1] += 1;

            let k2 = r;
            partial[2][k2] += v;
            counts[2][k2] += 1;

            let k3 = r + ((7 - c) >> 1);
            partial[3][k3] += v;
            counts[3][k3] += 1;

            let k4 = r + (7 - c);
            partial[4][k4] += v;
            counts[4][k4] += 1;

            let k5 = (7 - c) + (r >> 1);
            partial[5][k5] += v;
            counts[5][k5] += 1;

            let k6 = c;
            partial[6][k6] += v;
            counts[6][k6] += 1;

            let k7 = c + (r >> 1);
            partial[7][k7] += v;
            counts[7][k7] += 1;
        }
    }

    for d in 0..8 {
        let mut acc = 0.0f32;
        for k in 0..15 {
            let cnt = counts[d][k];
            if cnt > 0 {
                let s = partial[d][k];
                acc += (s * s) / (cnt as f32);
            }
        }
        cost[d] = acc;
    }

    let mut best_dir = 0usize;
    let mut best_cost = cost[0];
    for (d, &c) in cost.iter().enumerate().skip(1) {
        if c > best_cost {
            best_cost = c;
            best_dir = d;
        }
    }

    let ortho_cost = cost[(best_dir + 4) & 7];
    let dir_var = ((best_cost - ortho_cost).max(0.0)) / 64.0;

    CdefDirection8x8 {
        dir: best_dir as u8,
        dir_var,
        tangent: DIR_TANGENTS[best_dir],
    }
}

/// Computes local HDR/SDR perceptual noise sensitivity scaling (Invariant VI).
/// Normalizes JND sensitivity for SMPTE ST 2084 PQ (dark-to-mid codes vs speculars) and HLG.
#[inline]
pub fn hdr_perceptual_scale(mean_luma_8b: f32, transfer: TransferCurve) -> f32 {
    let norm = (mean_luma_8b / 255.0).clamp(0.0, 1.0);
    match transfer {
        TransferCurve::Pq => {
            // In PQ, [64..550]/1023 (~[16..138]/255) covers dark shadows to diffuse white (high JND sensitivity).
            // Above ~150/255 (>400 nits speculars), human spatial noise sensitivity tapers rapidly.
            if norm < 0.55 {
                1.18 - 0.18 * norm
            } else {
                (1.08 - (norm - 0.55) * 1.15).clamp(0.45, 1.08)
            }
        }
        TransferCurve::Hlg => {
            if norm <= 0.5 {
                1.05
            } else {
                (1.05 - (norm - 0.5) * 0.70).clamp(0.60, 1.05)
            }
        }
        TransferCurve::Sdr | TransferCurve::Auto => 1.0,
    }
}

/// Daala's 8x8 perceptual variance-ratio distortion kernel (daala_dist / cdef_dist).
/// Penalizes structural contrast smoothing (var_d << var_s) to prevent plastic textures.
pub fn daala_dist_8x8(
    src: &[f32],
    src_stride: usize,
    dst: &[f32],
    dst_stride: usize,
    transfer: TransferCurve,
) -> (f32, f32, f32) {
    let mut sum_s = 0.0f32;
    let mut sum_d = 0.0f32;
    let mut sq_s = 0.0f32;
    let mut sq_d = 0.0f32;
    let mut sse = 0.0f32;

    for r in 0..8 {
        let sr = r * src_stride;
        let dr = r * dst_stride;
        for c in 0..8 {
            let ps = src[sr + c];
            let pd = dst[dr + c];
            let diff = ps - pd;
            sum_s += ps;
            sum_d += pd;
            sq_s += ps * ps;
            sq_d += pd * pd;
            sse += diff * diff;
        }
    }

    let mean_s = sum_s / 64.0;
    let mean_d = sum_d / 64.0;
    let var_s = ((sq_s / 64.0) - mean_s * mean_s).max(0.0);
    let var_d = ((sq_d / 64.0) - mean_d * mean_d).max(0.0);

    let hdr_w = hdr_perceptual_scale(mean_s, transfer);
    let c1 = 25.0 * hdr_w;
    let c2 = 156.25 * hdr_w * hdr_w;

    let ratio = (var_s + var_d + c1) / (2.0 * (var_s * var_d + c2).sqrt()).max(1e-6);
    let dist = sse * ratio;

    (dist, var_s, var_d)
}
