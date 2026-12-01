use crate::mutagen::default_70mm_ar_coeffs;
use crate::types::{
    Av1anEncoder, FgsBalanceMode, FgsTableEntry, FramePriors, TimeUnitMode, VsSceneTelemetry,
};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Deterministic SplitMix64 PRNG derived strictly from (global_seed, scene_id, frame_idx)
/// guaranteeing bit-exact reproducibility across threads (Invariant V).
pub fn deterministic_grain_seed(global_seed: u16, scene_id: usize, frame_idx: usize) -> u16 {
    let mut x = (global_seed as u64)
        .wrapping_mul(0x9E3779B97F4A7C15)
        ^ (scene_id as u64).wrapping_mul(0xBF58476D1CE4E5B9)
        ^ (frame_idx as u64).wrapping_mul(0x94D049BB133111EB);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    ((x ^ (x >> 31)) % 64000 + 1000) as u16
}

pub fn frame_to_100ns(frame: usize, fps_num: u64, fps_den: u64) -> u64 {
    let num = (frame as u128) * 10_000_000u128 * (fps_den as u128);
    let den = fps_num.max(1) as u128;
    ((num + den / 2) / den) as u64
}

pub fn compute_fgs_retention_scale(grain_retain_pct: f32, balance_mode: FgsBalanceMode) -> f32 {
    let r = (grain_retain_pct / 100.0).clamp(0.0, 1.0);
    match balance_mode {
        FgsBalanceMode::Full => 1.0,
        FgsBalanceMode::Linear => (1.0 - r).max(0.0),
        FgsBalanceMode::Complement => (1.0 - r * r).max(0.0).sqrt(),
    }
}

/// Enforces AV1 Invariant IV syntactic constraints on scaling points and chroma rules.
fn sanitize_points(pts: &[(u8, u8)], scale: f32, max_count: usize) -> Vec<(u8, u8)> {
    let mut out: Vec<(u8, u8)> = Vec::with_capacity(max_count);
    let mut prev_x: Option<u8> = None;

    for &(x, v) in pts.iter().take(max_count) {
        if let Some(px) = prev_x {
            if x <= px {
                continue;
            }
        }
        let sv = ((v as f32) * scale).round().clamp(1.0, 255.0) as u8;
        out.push((x, sv));
        prev_x = Some(x);
    }
    out
}

pub fn sanitize_fgs_entry(e: &FgsTableEntry, is_monochrome: bool) -> FgsTableEntry {
    let mut out = e.clone();
    out.lag = out.lag.min(3);
    out.points_sy = sanitize_points(&e.points_sy, e.scale, 14);
    out.scale = 1.0;

    if is_monochrome || out.chroma_scaling_from_luma || out.points_sy.is_empty() {
        out.points_cb.clear();
        out.points_cr.clear();
        if is_monochrome {
            out.chroma_scaling_from_luma = false;
        }
    } else {
        out.points_cb = sanitize_points(&e.points_cb, e.scale, 10);
        out.points_cr = sanitize_points(&e.points_cr, e.scale, 10);
    }

    let expected_y = 2 * (out.lag as usize) * ((out.lag as usize) + 1);
    if out.ar_coeffs_y.len() != expected_y {
        out.ar_coeffs_y = default_70mm_ar_coeffs(out.lag);
    }
    let expected_c = expected_y + 1;
    if out.ar_coeffs_cb.len() != expected_c {
        out.ar_coeffs_cb = vec![0; expected_c];
    }
    if out.ar_coeffs_cr.len() != expected_c {
        out.ar_coeffs_cr = vec![0; expected_c];
    }
    out
}

fn aggregate_global_entry(entries: &[FgsTableEntry], is_monochrome: bool) -> FgsTableEntry {
    if entries.len() == 1 {
        return sanitize_fgs_entry(&entries[0], is_monochrome);
    }

    let mut lag_votes = [0.0f64; 4];
    for e in entries {
        if !e.apply_grain {
            continue;
        }
        let dur = e.end_frame.saturating_sub(e.start_frame).max(1) as f64;
        let avg_v: f64 = e.points_sy.iter().map(|&(_, v)| v as f64).sum::<f64>()
            / (e.points_sy.len().max(1) as f64);
        let w = if avg_v <= 1.1 { dur * 0.1 } else { dur };
        lag_votes[(e.lag as usize).min(3)] += w;
    }

    let dominant_lag = lag_votes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u8)
        .unwrap_or(2);

    let ref_entry = entries
        .iter()
        .find(|e| e.lag == dominant_lag && e.apply_grain)
        .unwrap_or(&entries[0]);

    let num_pts = ref_entry.points_sy.len();
    let mut agg_pts = Vec::with_capacity(num_pts);
    for pi in 0..num_pts {
        let luma = ref_entry.points_sy[pi].0;
        let mut acc_v = 0.0f64;
        let mut w_acc = 0.0f64;
        for e in entries {
            if e.apply_grain && e.points_sy.len() == num_pts {
                let dur = e.end_frame.saturating_sub(e.start_frame).max(1) as f64;
                let avg_v: f64 = e.points_sy.iter().map(|&(_, v)| v as f64).sum::<f64>()
                    / (e.points_sy.len().max(1) as f64);
                let w = if avg_v <= 1.1 { dur * 0.1 } else { dur };
                acc_v += w * ((e.points_sy[pi].1 as f64) * (e.scale as f64));
                w_acc += w;
            }
        }
        let v = if w_acc > 0.0 {
            (acc_v / w_acc).round().clamp(1.0, 255.0) as u8
        } else {
            ref_entry.points_sy[pi].1
        };
        agg_pts.push((luma, v));
    }

    let ar_len = 2 * (dominant_lag as usize) * ((dominant_lag as usize) + 1);
    let mut agg_ar = vec![0.0f64; ar_len];
    let mut ar_w = 0.0f64;

    for e in entries {
        if e.apply_grain && e.lag == dominant_lag && e.ar_coeffs_y.len() == ar_len {
            let dur = e.end_frame.saturating_sub(e.start_frame).max(1) as f64;
            for (k, &c) in e.ar_coeffs_y.iter().enumerate() {
                agg_ar[k] += dur * (c as f64);
            }
            ar_w += dur;
        }
    }

    let final_ar: Vec<i32> = if ar_w > 0.0 {
        agg_ar
            .into_iter()
            .map(|v| (v / ar_w).round().clamp(-128.0, 127.0) as i32)
            .collect()
    } else {
        default_70mm_ar_coeffs(dominant_lag)
    };

    let mut out = ref_entry.clone();
    out.start_frame = 0;
    out.end_frame = usize::MAX;
    out.lag = dominant_lag;
    out.ar_coeffs_y = final_ar;
    out.points_sy = agg_pts;
    out.scale = 1.0;
    sanitize_fgs_entry(&out, is_monochrome)
}

pub fn write_filmgrn1_table(
    path: &Path,
    entries: &[FgsTableEntry],
    time_unit: TimeUnitMode,
    fps_num: u64,
    fps_den: u64,
    is_monochrome: bool,
) -> std::io::Result<()> {
    let mut out = File::create(path)?;
    writeln!(out, "filmgrn1")?;

    if entries.is_empty() {
        return Ok(());
    }

    if time_unit == TimeUnitMode::Global {
        let agg = aggregate_global_entry(entries, is_monochrome);
        write_single_entry(&mut out, 0, u64::MAX, &agg)?;
        return Ok(());
    }

    for e in entries {
        let san = sanitize_fgs_entry(e, is_monochrome);
        let (start_ts, end_ts) = match time_unit {
            TimeUnitMode::Ns100 => (
                frame_to_100ns(san.start_frame, fps_num, fps_den),
                if san.end_frame == usize::MAX {
                    u64::MAX
                } else {
                    frame_to_100ns(san.end_frame, fps_num, fps_den)
                },
            ),
            TimeUnitMode::Frames | TimeUnitMode::Global => (
                san.start_frame as u64,
                if san.end_frame == usize::MAX {
                    u64::MAX
                } else {
                    san.end_frame as u64
                },
            ),
        };
        write_single_entry(&mut out, start_ts, end_ts, &san)?;
    }

    Ok(())
}

pub fn write_av1an_chunks_and_zones(
    chunk_dir: &Path,
    zones_path: Option<&Path>,
    encoder: Av1anEncoder,
    entries: &[FgsTableEntry],
    merge_threshold: f32,
    is_monochrome: bool,
) -> std::io::Result<usize> {
    fs::create_dir_all(chunk_dir)?;
    let abs_dir = fs::canonicalize(chunk_dir).unwrap_or_else(|_| chunk_dir.to_path_buf());

    let mut merged: Vec<FgsTableEntry> = Vec::new();
    for e in entries {
        if let Some(last) = merged.last_mut() {
            if last.apply_grain == e.apply_grain
                && last.lag == e.lag
                && last.points_sy.len() == e.points_sy.len()
            {
                let mean_delta: f32 = last
                    .points_sy
                    .iter()
                    .zip(e.points_sy.iter())
                    .map(|((_, a), (_, b))| ((*a as f32) * last.scale - (*b as f32) * e.scale).abs())
                    .sum::<f32>()
                    / (last.points_sy.len().max(1) as f32);

                if mean_delta <= merge_threshold {
                    last.end_frame = e.end_frame;
                    continue;
                }
            }
        }
        merged.push(e.clone());
    }

    let mut zones_file = if let Some(zp) = zones_path {
        Some(File::create(zp)?)
    } else {
        None
    };

    let (enc_name, flag_fmt) = match encoder {
        Av1anEncoder::SvtAv1 => ("svt-av1", "--fgs-table"),
        Av1anEncoder::Aom => ("aom", "--film-grain-table="),
        Av1anEncoder::Rav1e => ("rav1e", "--photon-noise-table"),
    };

    for (idx, e) in merged.iter().enumerate() {
        let san = sanitize_fgs_entry(e, is_monochrome);
        let chunk_file = abs_dir.join(format!("zone_{:05}.tbl", idx));
        let mut out = File::create(&chunk_file)?;
        writeln!(out, "filmgrn1")?;
        write_single_entry(&mut out, 0, u64::MAX, &san)?;

        if let Some(ref mut zf) = zones_file {
            if encoder == Av1anEncoder::Aom {
                writeln!(
                    zf,
                    "{} {} {} {}{}",
                    san.start_frame,
                    san.end_frame,
                    enc_name,
                    flag_fmt,
                    chunk_file.display()
                )?;
            } else {
                writeln!(
                    zf,
                    "{} {} {} {} {}",
                    san.start_frame,
                    san.end_frame,
                    enc_name,
                    flag_fmt,
                    chunk_file.display()
                )?;
            }
        }
    }

    Ok(merged.len())
}

fn write_single_entry(
    out: &mut File,
    start_ts: u64,
    end_ts: u64,
    e: &FgsTableEntry,
) -> std::io::Result<()> {
    let apply_int = if e.apply_grain { 1 } else { 0 };
    // Always write update_parameters = 1 in text filmgrn1 for universal libaom + SVT-AV1 safety
    writeln!(out, "E {start_ts} {end_ts} {apply_int} {} 1", e.seed)?;

    if !e.apply_grain {
        writeln!(out, "\tp 0 6 0 8 1 1 0 0 0 0 0 0")?;
        writeln!(out, "\tsY 0")?;
        writeln!(out, "\tsCb 0")?;
        writeln!(out, "\tsCr 0")?;
        writeln!(out, "\tcY")?;
        writeln!(out, "\tcCb 0")?;
        writeln!(out, "\tcCr 0")?;
        return Ok(());
    }

    let cfl = if e.chroma_scaling_from_luma { 1 } else { 0 };
    let (cb_m, cb_lm, cb_off, cr_m, cr_lm, cr_off) = if cfl == 0 && (!e.points_cb.is_empty() || !e.points_cr.is_empty()) {
        (128, 192, 256, 128, 192, 256)
    } else {
        (0, 0, 0, 0, 0, 0)
    };

    writeln!(
        out,
        "\tp {} 6 0 8 {} 1 {cb_m} {cb_lm} {cb_off} {cr_m} {cr_lm} {cr_off}",
        e.lag, cfl
    )?;

    let fmt_pts = |pts: &[(u8, u8)]| -> String {
        if pts.is_empty() {
            "0".to_string()
        } else {
            let s: Vec<String> = pts.iter().map(|&(l, v)| format!("{l} {v}")).collect();
            format!("{}  {}", pts.len(), s.join(" "))
        }
    };

    writeln!(out, "\tsY {}", fmt_pts(&e.points_sy))?;
    writeln!(out, "\tsCb {}", fmt_pts(&e.points_cb))?;
    writeln!(out, "\tsCr {}", fmt_pts(&e.points_cr))?;

    if e.ar_coeffs_y.is_empty() {
        writeln!(out, "\tcY")?;
    } else {
        let s: Vec<String> = e.ar_coeffs_y.iter().map(|v| v.to_string()).collect();
        writeln!(out, "\tcY {}", s.join(" "))?;
    }

    let cb_str: Vec<String> = e.ar_coeffs_cb.iter().map(|v| v.to_string()).collect();
    let cr_str: Vec<String> = e.ar_coeffs_cr.iter().map(|v| v.to_string()).collect();
    writeln!(out, "\tcCb {}", cb_str.join(" "))?;
    writeln!(out, "\tcCr {}", cr_str.join(" "))?;

    Ok(())
}

pub fn write_fgs_events_jsonl(
    path: &Path,
    entries: &[FgsTableEntry],
    bit_depth: usize,
    is_monochrome: bool,
) -> std::io::Result<()> {
    let mut out = File::create(path)?;
    for e in entries {
        let san = sanitize_fgs_entry(e, is_monochrome);
        let pts_y: Vec<String> = san.points_sy.iter().map(|(l, v)| format!("[{l},{v}]")).collect();
        let pts_cb: Vec<String> = san.points_cb.iter().map(|(l, v)| format!("[{l},{v}]")).collect();
        let pts_cr: Vec<String> = san.points_cr.iter().map(|(l, v)| format!("[{l},{v}]")).collect();
        let coeffs_y: Vec<String> = san.ar_coeffs_y.iter().map(|c| c.to_string()).collect();
        let coeffs_cb: Vec<String> = san.ar_coeffs_cb.iter().map(|c| c.to_string()).collect();
        let coeffs_cr: Vec<String> = san.ar_coeffs_cr.iter().map(|c| c.to_string()).collect();
        let has_chroma = !san.chroma_scaling_from_luma && (!san.points_cb.is_empty() || !san.points_cr.is_empty());
        let (cb_m, cb_lm, cb_off, cr_m, cr_lm, cr_off) = if has_chroma {
            (128, 192, 256, 128, 192, 256)
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        writeln!(
            out,
            "{{\"event\":\"FILM_GRAIN_EVENT\",\"start_frame\":{},\"end_frame\":{},\"apply_grain\":{},\"update_grain\":{},\"bit_depth\":{},\"ar_coeff_lag\":{},\"ar_coeff_shift\":6,\"grain_scale_shift\":0,\"scaling_shift\":8,\"overlap_flag\":1,\"chroma_scaling_from_luma\":{},\"clip_to_restricted_range\":{},\"random_seed\":{},\"cb_mult\":{},\"cb_luma_mult\":{},\"cb_offset\":{},\"cr_mult\":{},\"cr_luma_mult\":{},\"cr_offset\":{},\"scaling_points_y\":[{}],\"scaling_points_cb\":[{}],\"scaling_points_cr\":[{}],\"ar_coeffs_y\":[{}],\"ar_coeffs_cb\":[{}],\"ar_coeffs_cr\":[{}]}}",
            san.start_frame,
            san.end_frame,
            if san.apply_grain { 1 } else { 0 },
            if san.update_grain { 1 } else { 0 },
            bit_depth,
            san.lag,
            if san.chroma_scaling_from_luma { 1 } else { 0 },
            if san.clip_to_restricted_range { 1 } else { 0 },
            san.seed,
            cb_m,
            cb_lm,
            cb_off,
            cr_m,
            cr_lm,
            cr_off,
            pts_y.join(","),
            pts_cb.join(","),
            pts_cr.join(","),
            coeffs_y.join(","),
            coeffs_cb.join(","),
            coeffs_cr.join(",")
        )?;
    }
    Ok(())
}

pub fn write_svt_c_bridge(
    dir: &Path,
    entries: &[FgsTableEntry],
    bit_depth: usize,
    is_monochrome: bool,
) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let header_path = dir.join("ct_svt_fgs_bridge.h");
    let mut h = File::create(&header_path)?;

    writeln!(h, "/* Auto-generated by CT-AV1-FGS-ENGINE v{} (Apache-2.0) */", env!("CARGO_PKG_VERSION"))?;
    writeln!(h, "/* Provides static AomFilmGrain models for SVT-AV1 4.3.0+ FILM_GRAIN_EVENT API */")?;
    writeln!(h, "#ifndef CT_SVT_FGS_BRIDGE_H")?;
    writeln!(h, "#define CT_SVT_FGS_BRIDGE_H")?;
    writeln!(h)?;
    writeln!(h, "#include <stdint.h>")?;
    writeln!(h, "#include <stddef.h>")?;
    writeln!(h, "#include <string.h>")?;
    writeln!(h, "#include \"EbSvtAv1Enc.h\"")?;
    writeln!(h, "#include \"EbSvtAv1Formats.h\"")?;
    writeln!(h)?;
    writeln!(h, "typedef struct {{")?;
    writeln!(h, "    uint64_t start_frame;")?;
    writeln!(h, "    uint64_t end_frame;")?;
    writeln!(h, "    AomFilmGrain grain;")?;
    writeln!(h, "}} CtFgsSceneEvent;")?;
    writeln!(h)?;
    writeln!(h, "static CtFgsSceneEvent CT_FGS_EVENTS[] = {{")?;

    for e in entries {
        let san = sanitize_fgs_entry(e, is_monochrome);
        let mut pts_arr = vec!["{0, 0}".to_string(); 14];
        for (i, &(l, v)) in san.points_sy.iter().take(14).enumerate() {
            pts_arr[i] = format!("{{{l}, {v}}}");
        }

        let mut pts_cb_arr = vec!["{0, 0}".to_string(); 10];
        for (i, &(l, v)) in san.points_cb.iter().take(10).enumerate() {
            pts_cb_arr[i] = format!("{{{l}, {v}}}");
        }

        let mut pts_cr_arr = vec!["{0, 0}".to_string(); 10];
        for (i, &(l, v)) in san.points_cr.iter().take(10).enumerate() {
            pts_cr_arr[i] = format!("{{{l}, {v}}}");
        }

        let mut coeffs_arr = vec!["0".to_string(); 24];
        for (i, &c) in san.ar_coeffs_y.iter().take(24).enumerate() {
            coeffs_arr[i] = c.to_string();
        }

        let mut coeffs_cb_arr = vec!["0".to_string(); 25];
        for (i, &c) in san.ar_coeffs_cb.iter().take(25).enumerate() {
            coeffs_cb_arr[i] = c.to_string();
        }

        let mut coeffs_cr_arr = vec!["0".to_string(); 25];
        for (i, &c) in san.ar_coeffs_cr.iter().take(25).enumerate() {
            coeffs_cr_arr[i] = c.to_string();
        }

        let has_chroma = !san.chroma_scaling_from_luma && (!san.points_cb.is_empty() || !san.points_cr.is_empty());
        let (cb_m, cb_lm, cb_off, cr_m, cr_lm, cr_off) = if has_chroma {
            (128, 192, 256, 128, 192, 256)
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        let end_u64 = if san.end_frame == usize::MAX {
            u64::MAX
        } else {
            san.end_frame as u64
        };

        writeln!(h, "    {{")?;
        writeln!(h, "        .start_frame = {}ULL,", san.start_frame)?;
        writeln!(h, "        .end_frame = {}ULL,", end_u64)?;
        writeln!(h, "        .grain = {{")?;
        writeln!(h, "            .apply_grain = {},", if san.apply_grain { 1 } else { 0 })?;
        writeln!(h, "            .update_grain = {},", if san.update_grain { 1 } else { 0 })?;
        writeln!(h, "            .random_seed = {},", san.seed)?;
        writeln!(h, "            .num_y_points = {},", san.points_sy.len().min(14))?;
        writeln!(h, "            .scaling_points_y = {{{}}},", pts_arr.join(", "))?;
        writeln!(h, "            .num_cb_points = {},", san.points_cb.len().min(10))?;
        writeln!(h, "            .scaling_points_cb = {{{}}},", pts_cb_arr.join(", "))?;
        writeln!(h, "            .num_cr_points = {},", san.points_cr.len().min(10))?;
        writeln!(h, "            .scaling_points_cr = {{{}}},", pts_cr_arr.join(", "))?;
        writeln!(h, "            .scaling_shift = 8,")?;
        writeln!(h, "            .ar_coeff_lag = {},", san.lag)?;
        writeln!(h, "            .ar_coeffs_y = {{{}}},", coeffs_arr.join(", "))?;
        writeln!(h, "            .ar_coeffs_cb = {{{}}},", coeffs_cb_arr.join(", "))?;
        writeln!(h, "            .ar_coeffs_cr = {{{}}},", coeffs_cr_arr.join(", "))?;
        writeln!(h, "            .ar_coeff_shift = 6,")?;
        writeln!(h, "            .cb_mult = {},", cb_m)?;
        writeln!(h, "            .cb_luma_mult = {},", cb_lm)?;
        writeln!(h, "            .cb_offset = {},", cb_off)?;
        writeln!(h, "            .cr_mult = {},", cr_m)?;
        writeln!(h, "            .cr_luma_mult = {},", cr_lm)?;
        writeln!(h, "            .cr_offset = {},", cr_off)?;
        writeln!(h, "            .grain_scale_shift = 0,")?;
        writeln!(h, "            .chroma_scaling_from_luma = {},", if san.chroma_scaling_from_luma { 1 } else { 0 })?;
        writeln!(h, "            .overlap_flag = 1,")?;
        writeln!(h, "            .clip_to_restricted_range = {},", if san.clip_to_restricted_range { 1 } else { 0 })?;
        writeln!(h, "            .bit_depth = {}", bit_depth)?;
        writeln!(h, "        }}")?;
        writeln!(h, "    }},")?;
    }

    writeln!(h, "}};")?;
    writeln!(h)?;
    writeln!(h, "static const size_t CT_FGS_EVENT_COUNT = {};", entries.len())?;
    writeln!(h)?;
    writeln!(h, "static inline void ct_attach_film_grain_event(")?;
    writeln!(h, "    EbBufferHeaderType *pic_hdr,")?;
    writeln!(h, "    EbPrivDataNode *node,")?;
    writeln!(h, "    uint64_t frame_index")?;
    writeln!(h, ") {{")?;
    writeln!(h, "    for (size_t i = 0; i < CT_FGS_EVENT_COUNT; ++i) {{")?;
    writeln!(h, "        if (frame_index >= CT_FGS_EVENTS[i].start_frame && frame_index < CT_FGS_EVENTS[i].end_frame) {{")?;
    writeln!(h, "            memset(node, 0, sizeof(EbPrivDataNode));")?;
    writeln!(h, "            node->node_type = FILM_GRAIN_EVENT;")?;
    writeln!(h, "            node->data = &CT_FGS_EVENTS[i].grain;")?;
    writeln!(h, "            node->size = sizeof(AomFilmGrain);")?;
    writeln!(h, "            node->next = pic_hdr->pic_priv_data;")?;
    writeln!(h, "            pic_hdr->pic_priv_data = node;")?;
    writeln!(h, "            return;")?;
    writeln!(h, "        }}")?;
    writeln!(h, "    }}")?;
    writeln!(h, "}}")?;
    writeln!(h)?;
    writeln!(h, "#endif /* CT_SVT_FGS_BRIDGE_H */")?;

    Ok(())
}

pub fn write_frame_priors_jsonl(path: &Path, priors: &[FramePriors]) -> std::io::Result<()> {
    let mut out = File::create(path)?;
    for p in priors {
        let n = p.clean_struct_var_8x8.len().max(1) as f32;
        let mean_var: f32 = p.clean_struct_var_8x8.iter().sum::<f32>() / n;
        let mean_blk: f32 = p.source_blockiness_8x8.iter().sum::<f32>() / n;
        let mean_band: f32 = p.source_banding_risk_8x8.iter().sum::<f32>() / n;
        let mean_alpha: f32 = p.denoise_alpha_8x8.iter().sum::<f32>() / n;
        let mean_ret: f32 = p.grain_retain_8x8.iter().sum::<f32>() / n;

        writeln!(
            out,
            "{{\"frame_idx\":{},\"mean_clean_struct_var\":{:.3},\"mean_blockiness\":{:.3},\"mean_banding_risk\":{:.3},\"mean_denoise_alpha\":{:.3},\"mean_grain_retain\":{:.3},\"is_duplicate\":{},\"fade_dc_offset\":{:.3},\"fade_gain\":{:.3}}}",
            p.frame_idx, mean_var, mean_blk, mean_band, mean_alpha, mean_ret, p.is_duplicate_frame, p.fade_dc_offset, p.fade_gain
        )?;
    }
    Ok(())
}

pub fn write_vs_telemetry_json(
    path: &Path,
    grain_retain: f32,
    fgs_balance: FgsBalanceMode,
    telemetry: &[VsSceneTelemetry],
) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    let balance_str = match fgs_balance {
        FgsBalanceMode::Complement => "complement",
        FgsBalanceMode::Linear => "linear",
        FgsBalanceMode::Full => "full",
    };

    writeln!(f, "{{")?;
    writeln!(f, "  \"engine\": \"CT-AV1-FGS-ENGINE\",")?;
    writeln!(f, "  \"version\": \"3.0.0\",")?;
    writeln!(f, "  \"grain_retain_pct\": {:.2},", grain_retain)?;
    writeln!(f, "  \"fgs_balance\": \"{}\",", balance_str)?;
    writeln!(f, "  \"scenes\": [")?;

    for (i, t) in telemetry.iter().enumerate() {
        let comma = if i + 1 < telemetry.len() { "," } else { "" };
        writeln!(f, "    {{")?;
        writeln!(f, "      \"start_frame\": {},", t.start_frame)?;
        writeln!(f, "      \"end_frame\": {},", t.end_frame)?;
        writeln!(f, "      \"unwanted_noise_sigma\": {:.3},", t.unwanted_noise_sigma)?;
        writeln!(f, "      \"authentic_grain_sigma\": {:.3},", t.authentic_grain_sigma)?;
        writeln!(f, "      \"blockiness\": {:.3},", t.blockiness)?;
        writeln!(f, "      \"mean_luma\": {:.2},", t.mean_luma)?;
        writeln!(f, "      \"denoise_thsad\": {},", t.denoise_thsad)?;
        writeln!(f, "      \"degrain_thsad\": {}", t.degrain_thsad)?;
        writeln!(f, "    }}{}", comma)?;
    }

    writeln!(f, "  ]")?;
    writeln!(f, "}}")?;
    Ok(())
}

pub fn write_vs_plugin_module(path: &Path) -> std::io::Result<()> {
    let plugin_code = r####"# -*- coding: utf-8 -*-
"""
CT-AV1-FGS-ENGINE VapourSynth Auto-Denoise & Auto-Degrain Plugin Module
Licensed under the Apache License, Version 2.0

Supports both MVTools + RemoveGrain (when installed) and a built-in pure
VapourSynth core.std fallback with zero external plugins required.
"""

import json
import bisect
import vapoursynth as vs
from vapoursynth import core


def _load_telemetry(profile_path):
    with open(profile_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    scenes = data.get("scenes", [])
    starts = [s["start_frame"] for s in scenes]
    return data, scenes, starts


def _pure_core_auto_degrain(clip16, retain_weight, protect_lines):
    med = core.std.Median(clip16)
    clean_spatial = core.std.Expr([clip16, med], expr="x y - abs 1800 > y x ?")

    temp_light = core.std.AverageFrames(clean_spatial, weights=[1, 4, 1], scenechange=True)
    temp_strong = core.std.AverageFrames(clean_spatial, weights=[1, 2, 4, 2, 1], scenechange=True)

    if retain_weight >= 0.999:
        out = temp_light
    elif retain_weight <= 0.001:
        out = temp_strong
    else:
        out = core.std.Merge(temp_strong, temp_light, weight=retain_weight)

    if protect_lines:
        luma = core.std.ShufflePlanes(clean_spatial, planes=0, colorfamily=vs.GRAY)
        edges = core.std.Prewitt(luma)
        mask = core.std.Expr(edges, expr="x 2200 > 65535 0 ?")
        out = core.std.MaskedMerge(out, clean_spatial, mask)
    return out


def auto_degrain(
    clip: vs.VideoNode,
    profile: str = None,
    grain_retain: float = None,
    protect_lines: bool = True,
    blksize: int = 8,
    overlap: int = 4,
    thsad_denoise_override: int = None,
    thsad_degrain_override: int = None,
) -> vs.VideoNode:
    orig_format = clip.format
    if orig_format.bits_per_sample < 16:
        clip16 = core.resize.Point(clip, format=clip.format.replace(bits_per_sample=16))
    else:
        clip16 = clip

    telemetry_scenes = []
    scene_starts = []
    retain_pct = 0.0 if grain_retain is None else float(grain_retain)

    if profile is not None:
        data, telemetry_scenes, scene_starts = _load_telemetry(profile)
        if grain_retain is None:
            retain_pct = float(data.get("grain_retain_pct", 0.0))

    retain_pct = max(0.0, min(100.0, retain_pct))
    retain_weight = retain_pct / 100.0

    has_mv_rgvs = hasattr(core, "mv") and hasattr(core, "rgvs")
    if not has_mv_rgvs:
        processed = _pure_core_auto_degrain(clip16, retain_weight, protect_lines)
        if orig_format.bits_per_sample < 16:
            return core.resize.Point(processed, format=orig_format, dither_type="error_diffusion")
        return processed

    clean_spatial = core.rgvs.RemoveGrain(clip16, mode=1)
    pref = core.rgvs.RemoveGrain(clean_spatial, mode=11)

    super_render = core.mv.Super(clean_spatial, pel=2, sharp=2)
    super_search = core.mv.Super(pref, pel=2, sharp=2)

    bv2 = core.mv.Analyse(super_search, isb=True, delta=2, overlap=overlap, blksize=blksize, truemotion=False)
    bv1 = core.mv.Analyse(super_search, isb=True, delta=1, overlap=overlap, blksize=blksize, truemotion=False)
    fv1 = core.mv.Analyse(super_search, isb=False, delta=1, overlap=overlap, blksize=blksize, truemotion=False)
    fv2 = core.mv.Analyse(super_search, isb=False, delta=2, overlap=overlap, blksize=blksize, truemotion=False)

    edge_mask = None
    if protect_lines:
        luma_pref = core.std.ShufflePlanes(pref, planes=0, colorfamily=vs.GRAY)
        edges = core.std.Prewitt(luma_pref)
        edge_mask = core.std.Expr(edges, expr="x 2200 > 65535 0 ?").rgvs.RemoveGrain(mode=11)

    if telemetry_scenes:
        unique_pairs = sorted(set(
            (
                thsad_denoise_override if thsad_denoise_override is not None else int(s["denoise_thsad"]),
                thsad_degrain_override if thsad_degrain_override is not None else int(s["degrain_thsad"]),
            )
            for s in telemetry_scenes
        ))

        def quantize_thsad(val: int) -> int:
            return max(40, min(400, ((val + 10) // 20) * 20))

        clip_cache = {}

        def get_degrained_pair(d_noise: int, d_grain: int):
            key = (d_noise, d_grain)
            if key not in clip_cache:
                if retain_weight >= 0.999:
                    c_out = core.mv.Degrain2(
                        clip=clean_spatial, super=super_render,
                        mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                        thsad=d_noise, thscd1=200, thscd2=90
                    )
                elif retain_weight <= 0.001:
                    c_out = core.mv.Degrain2(
                        clip=clean_spatial, super=super_render,
                        mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                        thsad=d_grain, thscd1=200, thscd2=90
                    )
                else:
                    c_noise_free = core.mv.Degrain2(
                        clip=clean_spatial, super=super_render,
                        mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                        thsad=d_noise, thscd1=200, thscd2=90
                    )
                    c_fully_clean = core.mv.Degrain2(
                        clip=clean_spatial, super=super_render,
                        mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                        thsad=d_grain, thscd1=200, thscd2=90
                    )
                    c_out = core.std.Merge(c_fully_clean, c_noise_free, weight=retain_weight)

                if edge_mask is not None:
                    c_out = core.std.MaskedMerge(c_out, clean_spatial, edge_mask)
                clip_cache[key] = c_out
            return clip_cache[key]

        for dn, dg in unique_pairs:
            get_degrained_pair(quantize_thsad(dn), quantize_thsad(dg))

        def selector(n):
            idx = bisect.bisect_right(scene_starts, n) - 1
            if idx < 0:
                idx = 0
            s = telemetry_scenes[idx]
            dn = quantize_thsad(thsad_denoise_override if thsad_denoise_override is not None else int(s["denoise_thsad"]))
            dg = quantize_thsad(thsad_degrain_override if thsad_degrain_override is not None else int(s["degrain_thsad"]))
            return get_degrained_pair(dn, dg)

        processed = core.std.FrameEval(clean_spatial, selector)
    else:
        d_noise = thsad_denoise_override if thsad_denoise_override is not None else 95
        d_grain = thsad_degrain_override if thsad_degrain_override is not None else 200

        if retain_weight >= 0.999:
            processed = core.mv.Degrain2(
                clip=clean_spatial, super=super_render,
                mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                thsad=d_noise, thscd1=200, thscd2=90
            )
        elif retain_weight <= 0.001:
            processed = core.mv.Degrain2(
                clip=clean_spatial, super=super_render,
                mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                thsad=d_grain, thscd1=200, thscd2=90
            )
        else:
            c_noise_free = core.mv.Degrain2(
                clip=clean_spatial, super=super_render,
                mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                thsad=d_noise, thscd1=200, thscd2=90
            )
            c_fully_clean = core.mv.Degrain2(
                clip=clean_spatial, super=super_render,
                mvbw=bv1, mvbw2=bv2, mvfw=fv1, mvfw2=fv2,
                thsad=d_grain, thscd1=200, thscd2=90
            )
            processed = core.std.Merge(c_fully_clean, c_noise_free, weight=retain_weight)

        if edge_mask is not None:
            processed = core.std.MaskedMerge(processed, clean_spatial, edge_mask)

    if orig_format.bits_per_sample < 16:
        return core.resize.Point(processed, format=orig_format, dither_type="error_diffusion")
    return processed
"####;

    let mut f = File::create(path)?;
    f.write_all(plugin_code.as_bytes())?;
    Ok(())
}
