use clap::Parser;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;

use ct_fgs_engine::denoiser::denoise_and_degrain_frame;
use ct_fgs_engine::fgs_out::{
    compute_fgs_retention_scale, deterministic_grain_seed, write_av1an_chunks_and_zones,
    write_fgs_events_jsonl, write_filmgrn1_table, write_frame_priors_jsonl, write_svt_c_bridge,
    write_vs_plugin_module, write_vs_telemetry_json,
};
use ct_fgs_engine::motion::estimate_motion_field;
use ct_fgs_engine::mutagen::{
    classify_frame_auto, fallback_analyze_frame, generate_iso_photon_profile,
    get_subtle_70mm_profile, is_blank_frame, MutagenEngine,
};
use ct_fgs_engine::scene::{parse_av1an_scenes, SceneDetector};
use ct_fgs_engine::types::{
    Av1anEncoder, ChromaSubsampling, ColorRange, ContentType, FgsBalanceMode, FgsTableEntry,
    FramePriors, GrainChromaMode, GrainPolicy, GrainProfile, MutagenState, SourceRepairMode,
    TimeUnitMode, TransferCurve, TuneProfile, VsSceneTelemetry, YuvFrame,
};
use ct_fgs_engine::y4m::{Y4mStream, Y4mWriter};

#[derive(Parser, Debug)]
#[command(name = "CT-AV1-FGS-ENGINE")]
#[command(version = "3.1.1")]
#[command(about = "Psychovisual AV1 Film Grain Synthesis, Daala-Guided MCTF Denoiser, and SVT-AV1 Event Engine")]
struct Args {
    #[arg(short, long, required_unless_present = "emit_vs_plugin", help = "Path to .vpy script or video container (.mkv, .mp4, .y4m)")]
    input: Option<PathBuf>,

    #[arg(short, long, default_value = "70mm_grain.tbl", help = "Output .tbl file path")]
    output: PathBuf,

    #[arg(long, value_enum, default_value = "auto", help = "High-level psychovisual tuning profile (auto, film, clean, anime, screen, hdr)")]
    tune: TuneProfile,

    #[arg(long, value_enum, default_value = "auto", help = "High-level grain policy (auto, hybrid, preserve, synthesize, off)")]
    grain: GrainPolicy,

    #[arg(long, value_enum, default_value = "auto", help = "Source compression artifact repair mode (auto, off, deblock, deband, full)")]
    source_repair: SourceRepairMode,

    #[arg(long, value_enum, help = "Force content type classification (2d, 3d, live_action, screen)")]
    force_type: Option<ContentType>,

    #[arg(long, help = "Analyze and replicate existing real film grain from source (1:1 clone)")]
    tune_grain: bool,

    #[arg(long, help = "Exhaustive scene-by-scene search matching original source grain (Requires --tune-grain)")]
    fg_search_full: bool,

    #[arg(long, help = "Dynamic scene-adaptive 70mm grain search for clean/grainless content")]
    forced_fg_search_full: bool,

    #[arg(long, help = "Temporal rolling lookahead window in scenes (Only valid with full search modes)")]
    lookahead: Option<usize>,

    #[arg(long, help = "Path to Av1an scenes file (JSON or CSV); omit when VapourSynth alters frame count via Trim/IVTC")]
    scenes: Option<PathBuf>,

    #[arg(long, default_value_t = 1.0, help = "Global grain intensity multiplier")]
    intensity: f32,

    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(0..=1), help = "Noise bias filter: 1 = isolate pure grain; 0 = allow digital/compression noise synthesis")]
    no_noise_bias: u8,

    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=2), help = "Digital noise tuning (1: Transparent digital, 2: Balanced 70mm hybrid). Only valid when --no-noise-bias is 0")]
    tune_grain_noise_digital: Option<u8>,

    #[arg(long, value_enum, default_value = "on", help = "Advanced Mutagen spectral/NLM/MAD/Daala analysis module (on/off)")]
    mutagen: MutagenState,

    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(0..=2), help = "Bypass content-type bias & lock intensity on tuned grain (1: Lock both [default], 2: Lock force-type only, allow intensity, 0: Disabled)")]
    force_bypass: u8,

    #[arg(long, value_parser = clap::value_parser!(u32).range(50..=25600), conflicts_with = "photon_noise", help = "ISO-based photon noise scaling mode (e.g., 200, 400, 800, 1600)")]
    iso: Option<u32>,

    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64), conflicts_with = "iso", help = "Av1an-compatible photon noise level 1..64 (maps to ISO = value * 100)")]
    photon_noise: Option<u8>,

    #[arg(long, value_enum, default_value = "auto", help = "Transfer curve for ISO & HDR psychovisual scaling (auto, sdr, pq, hlg)")]
    transfer: TransferCurve,

    #[arg(long, value_enum, default_value = "auto", help = "Input color range (auto, limited, full)")]
    color_range: ColorRange,

    #[arg(long, value_enum, default_value = "auto", help = "Chroma grain synthesis policy (auto, on, off)")]
    grain_chroma: GrainChromaMode,

    #[arg(long, default_value_t = 1337, help = "Deterministic global PRNG seed for reproducible grain synthesis")]
    grain_seed: u16,

    #[arg(long, value_parser = clap::value_parser!(f32), help = "Percentage (0.0..100.0) of film grain retained after auto-degraining")]
    grain_retain: Option<f32>,

    #[arg(long, value_enum, default_value = "complement", help = "FGS balance mode (complement: RMS variance match, linear: 1-r, full: 100% detected)")]
    fgs_balance: FgsBalanceMode,

    #[arg(long, help = "Native zero-dependency Rust auto-denoised/degrained Y4M output path (use '-' for stdout pipe)")]
    output_y4m: Option<PathBuf>,

    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2), help = "MCTF temporal radius (1: fast 3-frame default, 2: deep 5-frame archival)")]
    mctf_radius: u8,

    #[arg(long, default_value_t = 1.0, help = "MCTF + Directional Bilateral denoiser strength (1.0 = full auto, 0.5 = gentle, 0.0 = off)")]
    denoise_strength: f32,

    #[arg(long, alias = "adv-detail-protect", default_value_t = 1.0, help = "Scharr/CDEF edge & texture protection scale (higher preserves more detail)")]
    denoise_detail_protect: f32,

    #[arg(long, help = "Disable 3x3 spatial mosquito/impulse clamp in native denoiser")]
    no_spatial_clamp: bool,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, help = "Enable Scharr line-art protection in native Rust denoiser")]
    protect_lines: bool,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, help = "Enable 4x4 Bayer dithering when encoding denoised Y4M output")]
    dither: bool,

    #[arg(long, value_enum, default_value = "100ns", help = "Timestamp unit in filmgrn1 table (100ns: SVT-AV1 4.3.0+ standard, frames, global)")]
    time_unit: TimeUnitMode,

    #[arg(long, help = "Directory to emit merged t=0 zone/chunk .tbl files for Av1an")]
    emit_chunk_tables: Option<PathBuf>,

    #[arg(long, help = "Generate ready-to-use Av1an --zones file pointing to merged per-zone .tbl files")]
    emit_av1an_zones: Option<PathBuf>,

    #[arg(long, value_enum, default_value = "svt-av1", help = "Target encoder syntax inside Av1an zones file (svt-av1, aom, rav1e)")]
    av1an_encoder: Av1anEncoder,

    #[arg(long, default_value_t = 1.0, help = "Merge consecutive scenes into one Av1an zone if mean sY delta <= threshold")]
    zone_merge_threshold: f32,

    #[arg(long, help = "Emit per-scene FILM_GRAIN_EVENT JSONL stream for SVT-AV1 4.3.0+")]
    emit_fgs_events: Option<PathBuf>,

    #[arg(long, help = "Directory to generate ct_svt_fgs_bridge.h C integration header for libSvtAv1Enc 4.3.0+")]
    emit_svt_c_bridge: Option<PathBuf>,

    #[arg(long, help = "Export per-frame FramePriors diagnostic JSONL (Invariant I inspection)")]
    export_priors: Option<PathBuf>,

    #[arg(long, help = "Export per-scene telemetry JSON for VapourSynth plugin")]
    export_vs_profile: Option<PathBuf>,

    #[arg(long, help = "Generate the VapourSynth Python plugin module (e.g., ct_fgs_vs.py)")]
    emit_vs_plugin: Option<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn build_entry_for_profile(
    scene_id: usize,
    start_f: usize,
    end_f: usize,
    prof: &GrainProfile,
    args: &Args,
    eff_tune_grain: bool,
    eff_fg_full: bool,
    eff_forced_full: bool,
    grain_off: bool,
    content_type: ContentType,
    digital_noise_mode: Option<u8>,
    target_iso: Option<u32>,
    effective_transfer: TransferCurve,
    effective_range: ColorRange,
    effective_tune_intensity: f32,
    retention_scale: f32,
    width: usize,
    height: usize,
) -> FgsTableEntry {
    let seed = deterministic_grain_seed(args.grain_seed, scene_id, start_f);
    let restricted_range = effective_range != ColorRange::Full;

    let explicit_screen = args.tune == TuneProfile::Screen || args.force_type == Some(ContentType::Screen);
    let auto_screen_scene = prof.screen_score > 0.50
        && args.tune == TuneProfile::Auto
        && args.force_type.is_none()
        && args.grain == GrainPolicy::Auto
        && !eff_tune_grain;

    if grain_off || explicit_screen || auto_screen_scene {
        return FgsTableEntry {
            start_frame: start_f,
            end_frame: end_f,
            apply_grain: false,
            update_grain: true,
            lag: 0,
            ar_coeffs_y: vec![],
            ar_coeffs_cb: vec![0],
            ar_coeffs_cr: vec![0],
            points_sy: vec![],
            points_cb: vec![],
            points_cr: vec![],
            chroma_scaling_from_luma: true,
            clip_to_restricted_range: restricted_range,
            scale: 1.0,
            seed,
        };
    }

    if eff_fg_full || (eff_tune_grain && !eff_forced_full) {
        if prof.avg_sigma >= 1.15 || digital_noise_mode.is_some() {
            let iso_boost = if args.force_bypass == 1 {
                1.0
            } else {
                target_iso.map(|i| (i as f32 / 100.0).sqrt()).unwrap_or(1.0)
            };
            let ar_len_c = 2 * (prof.lag as usize) * ((prof.lag as usize) + 1) + 1;
            let cb_ar = if prof.ar_coeffs_cb.len() == ar_len_c {
                prof.ar_coeffs_cb.clone()
            } else {
                vec![0; ar_len_c]
            };
            let cr_ar = if prof.ar_coeffs_cr.len() == ar_len_c {
                prof.ar_coeffs_cr.clone()
            } else {
                vec![0; ar_len_c]
            };
            return FgsTableEntry {
                start_frame: start_f,
                end_frame: end_f,
                apply_grain: true,
                update_grain: true,
                lag: prof.lag,
                ar_coeffs_y: prof.ar_coeffs_y.clone(),
                ar_coeffs_cb: cb_ar,
                ar_coeffs_cr: cr_ar,
                points_sy: prof.profile_sy.clone(),
                points_cb: prof.profile_cb.clone(),
                points_cr: prof.profile_cr.clone(),
                chroma_scaling_from_luma: prof.chroma_scaling_from_luma,
                clip_to_restricted_range: restricted_range,
                scale: effective_tune_intensity * retention_scale * iso_boost,
                seed,
            };
        }
    }

    if let Some(iso_val) = target_iso {
        let pure_digital = digital_noise_mode == Some(1);
        let (lag, ar_coeffs, iso_sy) = generate_iso_photon_profile(
            iso_val,
            width,
            height,
            effective_transfer,
            effective_range,
            pure_digital,
        );
        let ar_len_c = 2 * (lag as usize) * ((lag as usize) + 1) + 1;
        return FgsTableEntry {
            start_frame: start_f,
            end_frame: end_f,
            apply_grain: true,
            update_grain: true,
            lag,
            ar_coeffs_y: ar_coeffs,
            ar_coeffs_cb: vec![0; ar_len_c],
            ar_coeffs_cr: vec![0; ar_len_c],
            points_sy: iso_sy,
            points_cb: vec![],
            points_cr: vec![],
            chroma_scaling_from_luma: true,
            clip_to_restricted_range: restricted_range,
            scale: args.intensity * retention_scale,
            seed,
        };
    }

    let (lag, ar_coeffs, subtle_sy) =
        get_subtle_70mm_profile(content_type, prof.mean_luma, effective_range);
    let ar_len_c = 2 * (lag as usize) * ((lag as usize) + 1) + 1;
    FgsTableEntry {
        start_frame: start_f,
        end_frame: end_f,
        apply_grain: true,
        update_grain: true,
        lag,
        ar_coeffs_y: ar_coeffs,
        ar_coeffs_cb: vec![0; ar_len_c],
        ar_coeffs_cr: vec![0; ar_len_c],
        points_sy: subtle_sy,
        points_cb: vec![],
        points_cr: vec![],
        chroma_scaling_from_luma: true,
        clip_to_restricted_range: restricted_range,
        scale: args.intensity * retention_scale,
        seed,
    }
}

fn make_vs_telemetry(start_f: usize, end_f: usize, prof: &GrainProfile, denoise_strength: f32) -> VsSceneTelemetry {
    let s = denoise_strength.clamp(0.1, 3.0);
    let denoise_thsad = ((prof.unwanted_noise_sigma * 75.0
        + (prof.blockiness - 1.0).max(0.0) * 55.0)
        * s)
        .round()
        .clamp(40.0, 260.0) as u32;
    let degrain_thsad = (((prof.unwanted_noise_sigma + prof.avg_sigma) * 75.0) * s)
        .round()
        .clamp(denoise_thsad as f32, 380.0) as u32;

    VsSceneTelemetry {
        start_frame: start_f,
        end_frame: end_f,
        unwanted_noise_sigma: prof.unwanted_noise_sigma,
        authentic_grain_sigma: prof.avg_sigma,
        blockiness: prof.blockiness,
        mean_luma: prof.mean_luma,
        denoise_thsad,
        degrain_thsad,
    }
}

fn smooth_profile(window: &mut VecDeque<GrainProfile>, current: GrainProfile, max_len: usize) -> GrainProfile {
    if max_len == 0 {
        return current;
    }
    window.push_back(current.clone());
    while window.len() > max_len {
        window.pop_front();
    }
    let len_f = window.len() as f32;
    GrainProfile {
        lag: current.lag,
        ar_coeffs_y: current.ar_coeffs_y,
        ar_coeffs_cb: current.ar_coeffs_cb,
        ar_coeffs_cr: current.ar_coeffs_cr,
        profile_sy: current.profile_sy,
        profile_cb: current.profile_cb,
        profile_cr: current.profile_cr,
        chroma_scaling_from_luma: current.chroma_scaling_from_luma,
        avg_sigma: window.iter().map(|p| p.avg_sigma).sum::<f32>() / len_f,
        chroma_sigma: window.iter().map(|p| p.chroma_sigma).sum::<f32>() / len_f,
        unwanted_noise_sigma: window.iter().map(|p| p.unwanted_noise_sigma).sum::<f32>() / len_f,
        blockiness: window.iter().map(|p| p.blockiness).sum::<f32>() / len_f,
        blockiness_map_16x16: current.blockiness_map_16x16,
        block_cols_16: current.block_cols_16,
        block_rows_16: current.block_rows_16,
        mean_luma: window.iter().map(|p| p.mean_luma).sum::<f32>() / len_f,
        texture_complexity: window.iter().map(|p| p.texture_complexity).sum::<f32>() / len_f,
        hf_ratio: window.iter().map(|p| p.hf_ratio).sum::<f32>() / len_f,
        screen_score: window.iter().map(|p| p.screen_score).sum::<f32>() / len_f,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if let Some(ref plugin_path) = args.emit_vs_plugin {
        write_vs_plugin_module(plugin_path)?;
        eprintln!("[✓] VapourSynth plugin module written to: {}", plugin_path.display());
        if args.input.is_none() {
            return Ok(());
        }
    }

    let input_path = args.input.as_ref().ok_or("Input path (-i / --input) is required")?;

    let (eff_tune_grain, eff_fg_full, eff_forced_full, default_retain, grain_off) = match args.grain {
        GrainPolicy::Hybrid => (true, true, args.forced_fg_search_full, 50.0, false),
        GrainPolicy::Preserve => (false, false, false, 100.0, true),
        GrainPolicy::Synthesize => (true, true, false, 0.0, false),
        GrainPolicy::Off => (false, false, false, 0.0, true),
        GrainPolicy::Auto => {
            if args.tune == TuneProfile::Screen || args.tune == TuneProfile::Clean {
                (
                    args.tune_grain,
                    args.fg_search_full,
                    args.forced_fg_search_full,
                    0.0,
                    !args.tune_grain && !args.forced_fg_search_full && args.iso.is_none() && args.photon_noise.is_none(),
                )
            } else {
                (args.tune_grain, args.fg_search_full, args.forced_fg_search_full, 0.0, false)
            }
        }
    };

    let eff_grain_retain = args.grain_retain.unwrap_or(default_retain);
    if !(0.0..=100.0).contains(&eff_grain_retain) {
        eprintln!("[-] Error: --grain-retain must be between 0.0 and 100.0.");
        std::process::exit(1);
    }

    if args.no_noise_bias == 1 && args.tune_grain_noise_digital.is_some() {
        eprintln!("[-] Error: --tune-grain-noise-digital can ONLY be used when --no-noise-bias is 0.");
        std::process::exit(1);
    }

    let digital_noise_mode = if args.no_noise_bias == 0 {
        Some(args.tune_grain_noise_digital.unwrap_or(2))
    } else {
        None
    };

    if args.lookahead.is_some() && !eff_fg_full && !eff_forced_full {
        eprintln!("[-] Error: --lookahead requires --fg-search-full, --forced-fg-search-full, or --grain hybrid/synthesize.");
        std::process::exit(1);
    }

    if args.fg_search_full && !args.tune_grain {
        eprintln!("[-] Error: --fg-search-full requires --tune-grain.");
        std::process::exit(1);
    }

    let eff_denoise_strength = if args.tune == TuneProfile::Screen
        || args.force_type == Some(ContentType::Screen)
        || args.grain == GrainPolicy::Preserve
    {
        0.0
    } else {
        args.denoise_strength
    };

    let eff_protect_lines = match args.tune {
        TuneProfile::Anime => true,
        _ => args.protect_lines,
    };

    let target_iso: Option<u32> = args.iso.or_else(|| args.photon_noise.map(|n| (n as u32) * 100));

    eprintln!("[*] Initializing CT-AV1-FGS-ENGINE v3.1.1 (Prometheus-Ready | Apache-2.0)...");
    let mut stream = Y4mStream::from_input(input_path)?;
    let is_monochrome = stream.subsampling == ChromaSubsampling::Gray;

    let effective_transfer = match args.transfer {
        TransferCurve::Auto => {
            if args.tune == TuneProfile::Hdr && stream.detected_transfer == TransferCurve::Sdr {
                TransferCurve::Pq
            } else {
                stream.detected_transfer
            }
        }
        other => other,
    };
    let effective_range = match args.color_range {
        ColorRange::Auto => stream.detected_range,
        other => other,
    };

    eprintln!(
        "    - Stream: {}x{} | {}-bit | {:?} | FPS: {}/{} | Transfer: {:?} | Range: {:?}",
        stream.width,
        stream.height,
        stream.bit_depth,
        stream.subsampling,
        stream.fps_num,
        stream.fps_den,
        effective_transfer,
        effective_range
    );

    if let Some(iso_val) = target_iso {
        eprintln!("    - ISO Photon-Noise Active: ISO {}", iso_val);
    }

    let retention_scale = compute_fgs_retention_scale(eff_grain_retain, args.fgs_balance);
    let dense_mode = args.output_y4m.is_some() || args.export_priors.is_some();

    let mutagen_engine = MutagenEngine::new(
        args.no_noise_bias == 1,
        digital_noise_mode,
        effective_transfer,
        args.grain_chroma,
        dense_mode,
    );
    if args.mutagen == MutagenState::Off {
        eprintln!("[!] WARNING: Mutagen module is OFF. Using fallback analysis.");
    }

    let is_tuning_active = eff_tune_grain || digital_noise_mode.is_some();
    let mut content_type_opt = match args.force_type {
        Some(ct) => Some(ct),
        None => match args.tune {
            TuneProfile::Anime => Some(ContentType::TwoD),
            TuneProfile::Screen => Some(ContentType::Screen),
            TuneProfile::Film | TuneProfile::Hdr => Some(ContentType::LiveAction),
            _ => None,
        },
    };
    let lookahead_window = args.lookahead.unwrap_or(0);

    let mut entries: Vec<FgsTableEntry> = Vec::new();
    let mut vs_telemetry: Vec<VsSceneTelemetry> = Vec::new();
    let mut priors_log: Vec<FramePriors> = Vec::new();
    let mut lookahead_queue: VecDeque<GrainProfile> = VecDeque::new();

    if let Some(ref y4m_out_path) = args.output_y4m {
        let provided_scenes = if let Some(ref sc_path) = args.scenes {
            Some(parse_av1an_scenes(sc_path)?)
        } else {
            None
        };

        let mut scene_detector = SceneDetector::new(12, 300);
        let mut ring: VecDeque<(usize, YuvFrame, usize, bool, f32, f32)> = VecDeque::new();
        let mut scene_bounds: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        let mut scene_profiles: BTreeMap<usize, GrainProfile> = BTreeMap::new();
        let mut current_scene_id = 0usize;
        let mut eof_reached = false;
        let mut next_frame_idx = 0usize;

        while ring.len() < 3 && !eof_reached {
            if let Some(frame) = stream.read_next_yuv_frame() {
                let ctype = if let Some(ct) = content_type_opt {
                    ct
                } else if !is_blank_frame(&frame.y) {
                    let auto = classify_frame_auto(&frame.y, stream.width, stream.height);
                    eprintln!("[*] Content type auto-detected: {:?}", auto);
                    content_type_opt = Some(auto);
                    auto
                } else {
                    ContentType::LiveAction
                };

                let trans = scene_detector.evaluate_frame(&frame.y, stream.width, stream.height, next_frame_idx);
                let is_cut = if let Some(ref scenes) = provided_scenes {
                    scenes.iter().any(|s| s.start_frame == next_frame_idx && next_frame_idx > 0)
                } else {
                    trans.is_scenecut
                };

                if is_cut {
                    if let Some(bounds) = scene_bounds.get_mut(&current_scene_id) {
                        bounds.1 = next_frame_idx;
                    }
                    current_scene_id += 1;
                }

                scene_bounds
                    .entry(current_scene_id)
                    .and_modify(|b| b.1 = next_frame_idx + 1)
                    .or_insert((next_frame_idx, next_frame_idx + 1));

                let scene_len_now = next_frame_idx.saturating_sub(
                    scene_bounds.get(&current_scene_id).map(|b| b.0).unwrap_or(next_frame_idx),
                );
                if !scene_profiles.contains_key(&current_scene_id) || scene_len_now == 4 {
                    let analysis_ctype = if is_tuning_active && args.force_bypass >= 1 {
                        ContentType::LiveAction
                    } else {
                        ctype
                    };
                    let prev_y = ring.back().filter(|r| r.2 == current_scene_id).map(|r| r.1.y.as_slice());
                    let mf = prev_y.map(|p| estimate_motion_field(&frame.y, p, stream.width, stream.height, 16));
                    let prof = if args.mutagen == MutagenState::On {
                        mutagen_engine.analyze_frame(&frame.y, Some(&frame), prev_y, mf.as_ref(), stream.width, stream.height, analysis_ctype)
                    } else {
                        fallback_analyze_frame(&frame.y, stream.width, stream.height)
                    };
                    scene_profiles.insert(current_scene_id, smooth_profile(&mut lookahead_queue, prof, lookahead_window));
                }

                ring.push_back((
                    next_frame_idx,
                    frame,
                    current_scene_id,
                    trans.is_duplicate,
                    trans.fade_dc_offset,
                    trans.fade_gain,
                ));
                next_frame_idx += 1;
            } else {
                eof_reached = true;
            }
        }

        eprintln!(
            "[*] Native Rust Daala-Guided MCTF + Directional Bilateral + Debander (Strength: {:.2}x, Radius: {}) -> {}",
            eff_denoise_strength, args.mctf_radius, y4m_out_path.display()
        );
        let mut y4m_writer = Y4mWriter::create(y4m_out_path, &stream.raw_header_line, stream.bit_depth, args.dither)?;

        let mut content_type = content_type_opt.unwrap_or(ContentType::LiveAction);
        let (analysis_ctype, effective_tune_intensity) = if is_tuning_active && args.force_bypass >= 1 {
            let eff_int = if args.force_bypass == 1 { 1.0 } else { args.intensity };
            (ContentType::LiveAction, eff_int)
        } else {
            (content_type, args.intensity)
        };

        let mut center_pos = 0usize;
        let mut prev_cleaned: Option<(YuvFrame, FramePriors)> = None;

        while center_pos < ring.len() {
            while ring.len() - center_pos <= 2 && !eof_reached {
                if let Some(frame) = stream.read_next_yuv_frame() {
                    if content_type_opt.is_none() && !is_blank_frame(&frame.y) {
                        let auto = classify_frame_auto(&frame.y, stream.width, stream.height);
                        eprintln!("[*] Content type auto-detected on first active frame: {:?}", auto);
                        content_type_opt = Some(auto);
                        content_type = auto;
                    }

                    let trans = scene_detector.evaluate_frame(&frame.y, stream.width, stream.height, next_frame_idx);
                    let is_cut = if let Some(ref scenes) = provided_scenes {
                        scenes.iter().any(|s| s.start_frame == next_frame_idx && next_frame_idx > 0)
                    } else {
                        trans.is_scenecut
                    };

                    if is_cut {
                        if let Some(bounds) = scene_bounds.get_mut(&current_scene_id) {
                            bounds.1 = next_frame_idx;
                        }
                        current_scene_id += 1;
                    }

                    scene_bounds
                        .entry(current_scene_id)
                        .and_modify(|b| b.1 = next_frame_idx + 1)
                        .or_insert((next_frame_idx, next_frame_idx + 1));

                    let scene_len_now = next_frame_idx.saturating_sub(
                        scene_bounds.get(&current_scene_id).map(|b| b.0).unwrap_or(next_frame_idx),
                    );
                    if !scene_profiles.contains_key(&current_scene_id) || scene_len_now == 4 {
                        let prev_y = ring.back().filter(|r| r.2 == current_scene_id).map(|r| r.1.y.as_slice());
                        let mf = prev_y.map(|p| estimate_motion_field(&frame.y, p, stream.width, stream.height, 16));
                        let prof = if args.mutagen == MutagenState::On {
                            mutagen_engine.analyze_frame(&frame.y, Some(&frame), prev_y, mf.as_ref(), stream.width, stream.height, analysis_ctype)
                        } else {
                            fallback_analyze_frame(&frame.y, stream.width, stream.height)
                        };
                        scene_profiles.insert(current_scene_id, smooth_profile(&mut lookahead_queue, prof, lookahead_window));
                    }

                    ring.push_back((
                        next_frame_idx,
                        frame,
                        current_scene_id,
                        trans.is_duplicate,
                        trans.fade_dc_offset,
                        trans.fade_gain,
                    ));
                    next_frame_idx += 1;
                } else {
                    eof_reached = true;
                }
            }

            let (c_idx, ref c_frame, c_sid, is_dup, fade_dc, fade_g) = ring[center_pos];
            let prof_ref = &scene_profiles[&c_sid];
            let scene_denoise_strength = if prof_ref.screen_score > 0.50
                && args.tune == TuneProfile::Auto
                && args.force_type.is_none()
            {
                0.0
            } else {
                eff_denoise_strength
            };

            let (cleaned_frame, priors) = if is_dup {
                if let Some((ref prev_f, ref prev_p)) = prev_cleaned {
                    let mut p_dup = prev_p.clone();
                    p_dup.frame_idx = c_idx as u64;
                    p_dup.is_duplicate_frame = true;
                    p_dup.fade_dc_offset = 0.0;
                    p_dup.fade_gain = 1.0;
                    (prev_f.clone(), p_dup)
                } else {
                    let neighbors: [Option<&YuvFrame>; 5] = [None, None, Some(c_frame), None, None];
                    denoise_and_degrain_frame(
                        &neighbors,
                        prof_ref,
                        c_idx as u64,
                        eff_grain_retain,
                        eff_protect_lines,
                        scene_denoise_strength,
                        args.denoise_detail_protect,
                        !args.no_spatial_clamp,
                        effective_transfer,
                        args.source_repair,
                        is_dup,
                        fade_dc,
                        fade_g,
                        args.mctf_radius,
                    )
                }
            } else {
                let get_same_scene = |offset: isize| -> Option<&YuvFrame> {
                    let pos = center_pos as isize + offset;
                    if pos >= 0 && (pos as usize) < ring.len() && ring[pos as usize].2 == c_sid {
                        Some(&ring[pos as usize].1)
                    } else {
                        None
                    }
                };

                let neighbors: [Option<&YuvFrame>; 5] = [
                    get_same_scene(-2),
                    get_same_scene(-1),
                    Some(c_frame),
                    get_same_scene(1),
                    get_same_scene(2),
                ];

                denoise_and_degrain_frame(
                    &neighbors,
                    prof_ref,
                    c_idx as u64,
                    eff_grain_retain,
                    eff_protect_lines,
                    scene_denoise_strength,
                    args.denoise_detail_protect,
                    !args.no_spatial_clamp,
                    effective_transfer,
                    args.source_repair,
                    is_dup,
                    fade_dc,
                    fade_g,
                    args.mctf_radius,
                )
            };

            y4m_writer.write_frame(&cleaned_frame)?;
            if args.export_priors.is_some() {
                priors_log.push(priors.clone());
            }
            prev_cleaned = Some((cleaned_frame, priors));

            if c_idx % 120 == 0 {
                eprintln!(
                    "    - MCTF Emitted Frame {} (Scene {}{})",
                    c_idx,
                    c_sid + 1,
                    if is_dup { ", dup-clone" } else { "" }
                );
            }

            if center_pos >= 2 {
                ring.pop_front();
            } else {
                center_pos += 1;
            }
        }

        for (&sid, &(s_f, e_f)) in &scene_bounds {
            if let Some(prof) = scene_profiles.get(&sid) {
                entries.push(build_entry_for_profile(
                    sid,
                    s_f,
                    e_f,
                    prof,
                    &args,
                    eff_tune_grain,
                    eff_fg_full,
                    eff_forced_full,
                    grain_off,
                    content_type,
                    digital_noise_mode,
                    target_iso,
                    effective_transfer,
                    effective_range,
                    effective_tune_intensity,
                    retention_scale,
                    stream.width,
                    stream.height,
                ));
                vs_telemetry.push(make_vs_telemetry(s_f, e_f, prof, eff_denoise_strength));
            }
        }

        y4m_writer.flush()?;
    } else if eff_fg_full || eff_forced_full {
        let first_frame = stream.read_next_yuv_frame().ok_or("Failed to read initial frame")?;
        let mut content_type = if let Some(ct) = content_type_opt {
            eprintln!("[*] Content type forced/tuned: {:?}", ct);
            ct
        } else if !is_blank_frame(&first_frame.y) {
            let auto = classify_frame_auto(&first_frame.y, stream.width, stream.height);
            eprintln!("[*] Content type auto-detected: {:?}", auto);
            content_type_opt = Some(auto);
            auto
        } else {
            ContentType::LiveAction
        };

        let (analysis_ctype, effective_tune_intensity) = if is_tuning_active && args.force_bypass >= 1 {
            let eff_int = if args.force_bypass == 1 {
                eprintln!("    [*] --force-bypass 1 active: Locking --intensity to 1.0 & bypassing content bias.");
                1.0f32
            } else {
                eprintln!("    [*] --force-bypass 2 active: Bypassing content bias; applying --intensity {:.2}.", args.intensity);
                args.intensity
            };
            (ContentType::LiveAction, eff_int)
        } else {
            (content_type, args.intensity)
        };

        if let Some(ref sc_path) = args.scenes {
            let segments = parse_av1an_scenes(sc_path)?;
            eprintln!("    [+] Loaded {} scenes from: {}", segments.len(), sc_path.display());

            for (idx, seg) in segments.iter().enumerate() {
                let mid_point = (seg.start_frame + seg.end_frame) / 2;
                let target_prev = mid_point.saturating_sub(1);
                if stream.current_frame < target_prev {
                    let to_skip = target_prev - stream.current_frame;
                    if !stream.skip_frames(to_skip) {
                        let tail = stream.drain_stderr_tail();
                        if !tail.trim().is_empty() {
                            eprintln!("    [!] Stream ended early at frame {}. Process log:\n{}", stream.current_frame, tail.trim());
                        }
                        break;
                    }
                }

                let prev_opt = if target_prev == stream.current_frame && mid_point > 0 {
                    stream.read_next_luma_only()
                } else {
                    None
                };

                let curr_frame = if stream.current_frame == 0 && mid_point == 0 {
                    first_frame.clone()
                } else if let Some(f) = stream.read_next_yuv_frame() {
                    f
                } else {
                    break;
                };

                if content_type_opt.is_none() && !is_blank_frame(&curr_frame.y) {
                    let auto = classify_frame_auto(&curr_frame.y, stream.width, stream.height);
                    eprintln!("[*] Content type auto-detected on first active frame: {:?}", auto);
                    content_type_opt = Some(auto);
                    content_type = auto;
                }

                let mf = prev_opt.as_ref().map(|p| estimate_motion_field(&curr_frame.y, p, stream.width, stream.height, 16));
                let raw_prof = if args.mutagen == MutagenState::On {
                    mutagen_engine.analyze_frame(&curr_frame.y, Some(&curr_frame), prev_opt.as_deref(), mf.as_ref(), stream.width, stream.height, analysis_ctype)
                } else {
                    fallback_analyze_frame(&curr_frame.y, stream.width, stream.height)
                };

                let prof = smooth_profile(&mut lookahead_queue, raw_prof, lookahead_window);
                entries.push(build_entry_for_profile(
                    idx,
                    seg.start_frame,
                    seg.end_frame,
                    &prof,
                    &args,
                    eff_tune_grain,
                    eff_fg_full,
                    eff_forced_full,
                    grain_off,
                    content_type,
                    digital_noise_mode,
                    target_iso,
                    effective_transfer,
                    effective_range,
                    effective_tune_intensity,
                    retention_scale,
                    stream.width,
                    stream.height,
                ));
                vs_telemetry.push(make_vs_telemetry(seg.start_frame, seg.end_frame, &prof, eff_denoise_strength));

                if idx % 10 == 0 || idx == segments.len() - 1 {
                    eprintln!(
                        "    - Segment {}/{} [{}..{}]: Luma={:.1} | Grain={:.2} | Noise={:.2} | Lag={}",
                        idx + 1,
                        segments.len(),
                        seg.start_frame,
                        seg.end_frame,
                        prof.mean_luma,
                        prof.avg_sigma,
                        prof.unwanted_noise_sigma,
                        prof.lag
                    );
                }
            }
        } else {
            eprintln!("[*] Running single-pass native scene detector (no --scenes provided)...");
            let mut scene_detector = SceneDetector::new(12, 300);
            scene_detector.evaluate_frame(&first_frame.y, stream.width, stream.height, 0);

            let mut scene_start = 0usize;
            let mut prev_luma = first_frame.y.clone();
            let mut scene_mid_pair: Option<(Vec<f32>, YuvFrame)> = Some((first_frame.y.clone(), first_frame));
            let mut frame_idx = 1usize;

            while let Some(curr_yuv) = stream.read_next_yuv_frame() {
                if content_type_opt.is_none() && !is_blank_frame(&curr_yuv.y) {
                    let auto = classify_frame_auto(&curr_yuv.y, stream.width, stream.height);
                    eprintln!("[*] Content type auto-detected on first active frame: {:?}", auto);
                    content_type_opt = Some(auto);
                    content_type = auto;
                }

                let trans = scene_detector.evaluate_frame(&curr_yuv.y, stream.width, stream.height, frame_idx);

                if frame_idx.saturating_sub(scene_start) == 24 || scene_mid_pair.is_none() {
                    scene_mid_pair = Some((prev_luma.clone(), curr_yuv.clone()));
                }

                if trans.is_scenecut {
                    let (ref p_frame, ref c_yuv) = scene_mid_pair.as_ref().unwrap();
                    let mf = estimate_motion_field(&c_yuv.y, p_frame, stream.width, stream.height, 16);
                    let raw_prof = if args.mutagen == MutagenState::On {
                        mutagen_engine.analyze_frame(&c_yuv.y, Some(c_yuv), Some(p_frame.as_slice()), Some(&mf), stream.width, stream.height, analysis_ctype)
                    } else {
                        fallback_analyze_frame(&c_yuv.y, stream.width, stream.height)
                    };

                    let sid = entries.len();
                    let prof = smooth_profile(&mut lookahead_queue, raw_prof, lookahead_window);
                    entries.push(build_entry_for_profile(
                        sid,
                        scene_start,
                        frame_idx,
                        &prof,
                        &args,
                        eff_tune_grain,
                        eff_fg_full,
                        eff_forced_full,
                        grain_off,
                        content_type,
                        digital_noise_mode,
                        target_iso,
                        effective_transfer,
                        effective_range,
                        effective_tune_intensity,
                        retention_scale,
                        stream.width,
                        stream.height,
                    ));
                    vs_telemetry.push(make_vs_telemetry(scene_start, frame_idx, &prof, eff_denoise_strength));

                    eprintln!(
                        "    - Native Scene {} [{}..{}]: Luma={:.1} | Grain={:.2} | Lag={}",
                        entries.len(),
                        scene_start,
                        frame_idx,
                        prof.mean_luma,
                        prof.avg_sigma,
                        prof.lag
                    );

                    scene_start = frame_idx;
                    scene_mid_pair = None;
                }

                prev_luma = curr_yuv.y;
                frame_idx += 1;
            }

            if scene_start < frame_idx {
                let (ref p_frame, ref c_yuv) = scene_mid_pair.unwrap_or_else(|| {
                    let dummy = YuvFrame {
                        width: stream.width,
                        height: stream.height,
                        chroma_width: stream.chroma_width,
                        chroma_height: stream.chroma_height,
                        bit_depth: stream.bit_depth,
                        subsampling: stream.subsampling,
                        y: prev_luma.clone(),
                        u: vec![],
                        v: vec![],
                    };
                    (prev_luma.clone(), dummy)
                });
                let mf = estimate_motion_field(&c_yuv.y, p_frame, stream.width, stream.height, 16);
                let raw_prof = if args.mutagen == MutagenState::On {
                    mutagen_engine.analyze_frame(&c_yuv.y, Some(c_yuv), Some(p_frame.as_slice()), Some(&mf), stream.width, stream.height, analysis_ctype)
                } else {
                    fallback_analyze_frame(&c_yuv.y, stream.width, stream.height)
                };
                let sid = entries.len();
                let prof = smooth_profile(&mut lookahead_queue, raw_prof, lookahead_window);
                entries.push(build_entry_for_profile(
                    sid,
                    scene_start,
                    frame_idx,
                    &prof,
                    &args,
                    eff_tune_grain,
                    eff_fg_full,
                    eff_forced_full,
                    grain_off,
                    content_type,
                    digital_noise_mode,
                    target_iso,
                    effective_transfer,
                    effective_range,
                    effective_tune_intensity,
                    retention_scale,
                    stream.width,
                    stream.height,
                ));
                vs_telemetry.push(make_vs_telemetry(scene_start, frame_idx, &prof, eff_denoise_strength));
            }
        }
    } else {
        eprintln!("[*] Generating fast static global FGS table...");
        let frame0 = stream.read_next_yuv_frame().ok_or("Failed to read frame 0")?;
        let frame1_opt = stream.read_next_yuv_frame();

        let content_type = if let Some(ct) = content_type_opt {
            eprintln!("[*] Content type forced/tuned: {:?}", ct);
            ct
        } else {
            let auto = classify_frame_auto(&frame0.y, stream.width, stream.height);
            eprintln!("[*] Content type auto-detected: {:?}", auto);
            auto
        };

        let (analysis_ctype, effective_tune_intensity) = if is_tuning_active && args.force_bypass >= 1 {
            let eff_int = if args.force_bypass == 1 { 1.0 } else { args.intensity };
            (ContentType::LiveAction, eff_int)
        } else {
            (content_type, args.intensity)
        };

        let mf = frame1_opt.as_ref().map(|f1| estimate_motion_field(&f1.y, &frame0.y, stream.width, stream.height, 16));
        let prof = if args.mutagen == MutagenState::On {
            if let Some(ref f1) = frame1_opt {
                mutagen_engine.analyze_frame(&f1.y, Some(f1), Some(&frame0.y), mf.as_ref(), stream.width, stream.height, analysis_ctype)
            } else {
                mutagen_engine.analyze_frame(&frame0.y, Some(&frame0), None, None, stream.width, stream.height, analysis_ctype)
            }
        } else {
            fallback_analyze_frame(&frame0.y, stream.width, stream.height)
        };

        let entry = build_entry_for_profile(
            0,
            0,
            usize::MAX,
            &prof,
            &args,
            eff_tune_grain,
            eff_fg_full,
            eff_forced_full,
            grain_off,
            content_type,
            digital_noise_mode,
            target_iso,
            effective_transfer,
            effective_range,
            effective_tune_intensity,
            retention_scale,
            stream.width,
            stream.height,
        );
        vs_telemetry.push(make_vs_telemetry(0, 999999999, &prof, eff_denoise_strength));
        entries.push(entry);
    }

    let effective_time_unit = if entries.len() == 1 && entries[0].end_frame == usize::MAX {
        TimeUnitMode::Global
    } else {
        args.time_unit
    };

    write_filmgrn1_table(
        &args.output,
        &entries,
        effective_time_unit,
        stream.fps_num,
        stream.fps_den,
        is_monochrome,
    )?;
    eprintln!("[✓] FGS table ({:?}) written to: {}", effective_time_unit, args.output.display());

    if args.emit_chunk_tables.is_some() || args.emit_av1an_zones.is_some() {
        let chunk_dir = args
            .emit_chunk_tables
            .clone()
            .unwrap_or_else(|| PathBuf::from("ct_av1an_zones_tbl"));

        let zone_count = write_av1an_chunks_and_zones(
            &chunk_dir,
            args.emit_av1an_zones.as_deref(),
            args.av1an_encoder,
            &entries,
            args.zone_merge_threshold,
            is_monochrome,
        )?;
        eprintln!("[✓] Emitted {} merged zone tables into: {}", zone_count, chunk_dir.display());
        if let Some(ref zp) = args.emit_av1an_zones {
            eprintln!(
                "[✓] Av1an zones file written to: {} (pass via `av1an --zones {}` WITHOUT --fgs-table inside -v)",
                zp.display(),
                zp.display()
            );
        }
    }

    if let Some(ref events_path) = args.emit_fgs_events {
        write_fgs_events_jsonl(events_path, &entries, stream.bit_depth, is_monochrome)?;
        eprintln!("[✓] SVT-AV1 FILM_GRAIN_EVENT JSONL written to: {}", events_path.display());
    }

    if let Some(ref bridge_dir) = args.emit_svt_c_bridge {
        write_svt_c_bridge(bridge_dir, &entries, stream.bit_depth, is_monochrome)?;
        eprintln!("[✓] SVT-AV1 4.3.0+ C Bridge header written to: {}/ct_svt_fgs_bridge.h", bridge_dir.display());
    }

    if let Some(ref priors_path) = args.export_priors {
        write_frame_priors_jsonl(priors_path, &priors_log)?;
        eprintln!("[✓] Prometheus FramePriors diagnostics written to: {}", priors_path.display());
    }

    if let Some(ref vs_prof_path) = args.export_vs_profile {
        write_vs_telemetry_json(vs_prof_path, eff_grain_retain, args.fgs_balance, &vs_telemetry)?;
        eprintln!("[✓] VapourSynth telemetry exported to: {}", vs_prof_path.display());
    }

    Ok(())
}
