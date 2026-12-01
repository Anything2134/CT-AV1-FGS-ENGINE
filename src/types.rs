#[cfg(feature = "cli")]
use clap::ValueEnum;

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContentType {
    #[cfg_attr(feature = "cli", value(name = "2d"))]
    TwoD,
    #[cfg_attr(feature = "cli", value(name = "3d"))]
    ThreeD,
    #[cfg_attr(feature = "cli", value(name = "live_action", alias = "live-action"))]
    LiveAction,
    #[cfg_attr(feature = "cli", value(name = "screen"))]
    Screen,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TuneProfile {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "film"))]
    Film,
    #[cfg_attr(feature = "cli", value(name = "clean"))]
    Clean,
    #[cfg_attr(feature = "cli", value(name = "anime"))]
    Anime,
    #[cfg_attr(feature = "cli", value(name = "screen"))]
    Screen,
    #[cfg_attr(feature = "cli", value(name = "hdr"))]
    Hdr,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GrainPolicy {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "hybrid"))]
    Hybrid,
    #[cfg_attr(feature = "cli", value(name = "preserve"))]
    Preserve,
    #[cfg_attr(feature = "cli", value(name = "synthesize"))]
    Synthesize,
    #[cfg_attr(feature = "cli", value(name = "off"))]
    Off,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceRepairMode {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "off"))]
    Off,
    #[cfg_attr(feature = "cli", value(name = "deblock"))]
    Deblock,
    #[cfg_attr(feature = "cli", value(name = "deband"))]
    Deband,
    #[cfg_attr(feature = "cli", value(name = "full"))]
    Full,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GrainChromaMode {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "on"))]
    On,
    #[cfg_attr(feature = "cli", value(name = "off"))]
    Off,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MutagenState {
    #[cfg_attr(feature = "cli", value(name = "on"))]
    On,
    #[cfg_attr(feature = "cli", value(name = "off"))]
    Off,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransferCurve {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "sdr"))]
    Sdr,
    #[cfg_attr(feature = "cli", value(name = "pq"))]
    Pq,
    #[cfg_attr(feature = "cli", value(name = "hlg"))]
    Hlg,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorRange {
    #[cfg_attr(feature = "cli", value(name = "auto"))]
    Auto,
    #[cfg_attr(feature = "cli", value(name = "limited"))]
    Limited,
    #[cfg_attr(feature = "cli", value(name = "full"))]
    Full,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FgsBalanceMode {
    #[cfg_attr(feature = "cli", value(name = "complement"))]
    Complement,
    #[cfg_attr(feature = "cli", value(name = "linear"))]
    Linear,
    #[cfg_attr(feature = "cli", value(name = "full"))]
    Full,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TimeUnitMode {
    #[cfg_attr(feature = "cli", value(name = "100ns"))]
    Ns100,
    #[cfg_attr(feature = "cli", value(name = "frames"))]
    Frames,
    #[cfg_attr(feature = "cli", value(name = "global"))]
    Global,
}

#[cfg_attr(feature = "cli", derive(ValueEnum))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Av1anEncoder {
    #[cfg_attr(feature = "cli", value(name = "svt-av1"))]
    SvtAv1,
    #[cfg_attr(feature = "cli", value(name = "aom"))]
    Aom,
    #[cfg_attr(feature = "cli", value(name = "rav1e"))]
    Rav1e,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChromaSubsampling {
    Gray,
    Yuv420,
    Yuv422,
    Yuv444,
}

/// Zero-copy plane view abstraction allowing `ct_fgs_engine` to analyze both internal
/// `[f32]` slices and `rav1e` 10-bit `&[u16]` strided frame planes without cloning.
pub trait PlaneSource10: Sync {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// Returns pixel value normalized to exact 8-bit equivalent scale (`val / 2^(bd-8)`).
    fn sample_norm(&self, x: usize, y: usize) -> f32;
}

/// Borrowed 8-to-16-bit integer strided plane view (zero heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct PlaneView10<'a> {
    pub data: &'a [u16],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub bit_depth: usize,
}

impl<'a> PlaneView10<'a> {
    #[inline]
    pub fn new(data: &'a [u16], width: usize, height: usize, stride: usize, bit_depth: usize) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            bit_depth: bit_depth.max(8),
        }
    }
}

impl<'a> PlaneSource10 for PlaneView10<'a> {
    #[inline]
    fn width(&self) -> usize {
        self.width
    }
    #[inline]
    fn height(&self) -> usize {
        self.height
    }
    #[inline]
    fn sample_norm(&self, x: usize, y: usize) -> f32 {
        let shift = self.bit_depth.saturating_sub(8);
        (self.data[y * self.stride + x] as f32) / ((1u32 << shift) as f32)
    }
}

/// Borrowed YUV 10-bit strided frame view for zero-copy integration with Prometheus (`rav1e`).
#[derive(Clone, Copy, Debug)]
pub struct YuvFrame10Ref<'a> {
    pub y: PlaneView10<'a>,
    pub u: Option<PlaneView10<'a>>,
    pub v: Option<PlaneView10<'a>>,
    pub subsampling: ChromaSubsampling,
}

impl<'a> YuvFrame10Ref<'a> {
    /// Materializes an owned `YuvFrame` when full temporal MCTF buffering is required.
    pub fn to_yuv_frame(&self) -> YuvFrame {
        let copy_plane = |pv: &PlaneView10<'a>| -> Vec<f32> {
            let inv = 1.0 / ((1u32 << pv.bit_depth.saturating_sub(8)) as f32);
            let mut out = Vec::with_capacity(pv.width * pv.height);
            for y in 0..pv.height {
                let row = y * pv.stride;
                for x in 0..pv.width {
                    out.push((pv.data[row + x] as f32) * inv);
                }
            }
            out
        };

        let (cw, ch, u_vec, v_vec) = match (&self.u, &self.v) {
            (Some(pu), Some(pv)) => (pu.width, pu.height, copy_plane(pu), copy_plane(pv)),
            _ => (0, 0, Vec::new(), Vec::new()),
        };

        YuvFrame {
            width: self.y.width,
            height: self.y.height,
            chroma_width: cw,
            chroma_height: ch,
            bit_depth: self.y.bit_depth,
            subsampling: self.subsampling,
            y: copy_plane(&self.y),
            u: u_vec,
            v: v_vec,
        }
    }
}

/// Lightweight borrowed view over normalized `[f32]` planes.
#[derive(Clone, Copy, Debug)]
pub struct F32PlaneView<'a> {
    pub data: &'a [f32],
    pub width: usize,
    pub height: usize,
}

impl<'a> PlaneSource10 for F32PlaneView<'a> {
    #[inline]
    fn width(&self) -> usize {
        self.width
    }
    #[inline]
    fn height(&self) -> usize {
        self.height
    }
    #[inline]
    fn sample_norm(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

#[derive(Clone, Debug)]
pub struct YuvFrame {
    pub width: usize,
    pub height: usize,
    pub chroma_width: usize,
    pub chroma_height: usize,
    pub bit_depth: usize,
    pub subsampling: ChromaSubsampling,
    pub y: Vec<f32>,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SceneSegment {
    pub start_frame: usize,
    pub end_frame: usize,
}

#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub struct MotionVector {
    pub dx: f32,
    pub dy: f32,
    pub sad: f32,
    pub satd: f32,
    pub confidence: f32,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct MotionField {
    pub cols: usize,
    pub rows: usize,
    pub block_size: usize,
    pub vectors: Vec<MotionVector>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct GrainProfile {
    pub lag: u8,
    pub ar_coeffs_y: Vec<i32>,
    pub ar_coeffs_cb: Vec<i32>,
    pub ar_coeffs_cr: Vec<i32>,
    pub profile_sy: Vec<(u8, u8)>,
    pub profile_cb: Vec<(u8, u8)>,
    pub profile_cr: Vec<(u8, u8)>,
    pub chroma_scaling_from_luma: bool,
    pub avg_sigma: f32,
    pub chroma_sigma: f32,
    pub unwanted_noise_sigma: f32,
    pub blockiness: f32,
    pub blockiness_map_16x16: Vec<f32>,
    pub block_cols_16: usize,
    pub block_rows_16: usize,
    pub mean_luma: f32,
    pub texture_complexity: f32,
    pub hf_ratio: f32,
    pub screen_score: f32,
}

#[derive(Clone, Debug)]
pub struct FgsTableEntry {
    pub start_frame: usize,
    pub end_frame: usize,
    pub apply_grain: bool,
    pub update_grain: bool,
    pub lag: u8,
    pub ar_coeffs_y: Vec<i32>,
    pub ar_coeffs_cb: Vec<i32>,
    pub ar_coeffs_cr: Vec<i32>,
    pub points_sy: Vec<(u8, u8)>,
    pub points_cb: Vec<(u8, u8)>,
    pub points_cr: Vec<(u8, u8)>,
    pub chroma_scaling_from_luma: bool,
    pub clip_to_restricted_range: bool,
    pub scale: f32,
    pub seed: u16,
}

/// Prometheus Invariant I: Dense read-only pre-denoising priors passed downstream to RDO/filters.
#[derive(Clone, Debug)]
pub struct FramePriors {
    pub frame_idx: u64,
    pub clean_struct_var_8x8: Vec<f32>,
    pub source_blockiness_8x8: Vec<f32>,
    pub source_banding_risk_8x8: Vec<f32>,
    pub denoise_alpha_8x8: Vec<f32>,
    pub grain_retain_8x8: Vec<f32>,
    pub is_duplicate_frame: bool,
    pub fade_dc_offset: f32,
    pub fade_gain: f32,
}

#[derive(Clone, Debug)]
pub struct VsSceneTelemetry {
    pub start_frame: usize,
    pub end_frame: usize,
    pub unwanted_noise_sigma: f32,
    pub authentic_grain_sigma: f32,
    pub blockiness: f32,
    pub mean_luma: f32,
    pub denoise_thsad: u32,
    pub degrain_thsad: u32,
}
