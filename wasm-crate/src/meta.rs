//! Serializes real upstream NTSCRT parameter metadata, defaults, and preset
//! tables directly from `ntscrt-web-engine` and `ntscrt-codec` so the web UI
//! never hardcodes or approximates a single control.

use ntscrt_codec::{DigitalFormat, DigitalGroup, DigitalParam, DigitalParamKind};
use ntscrt_web_engine::glitch::params::{
    self as gparams, Group as GlitchGroup, Kind as GlitchKind, VcrCondition, CONNECTIONS,
    CONNECTION_KEYS, DECKS, DECK_KEYS, PARAMS as GLITCH_PARAMS, TAPES, TAPE_KEYS, VCR_ID,
};
use ntscrt_web_engine::{
    app_shader_defaults, ntsc_default_values, ntsc_settings, DownscaleMethod, NtscKind,
    NtscSetting, CRT_SHADERS, HIDDEN_FROM_PANEL,
};

use crate::howl::{
    Group as HowlGroup, Kind as HowlKind, Param as HowlParam, PARAMS as HowlParams,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct AppMetadata {
    pub ntscrt_sha: &'static str,
    pub downscale_methods: Vec<ChoiceItem>,
    pub downscale_presets: Vec<DownscalePresetItem>,
    pub crop_ratios: Vec<CropRatioItem>,
    pub crt_shaders: Vec<CrtShaderMeta>,
    pub ntsc_schema: Vec<NtscSettingMeta>,
    pub ntsc_defaults: serde_json::Map<String, Value>,
    pub ntsc_hidden: Vec<&'static str>,
    pub digital_groups: Vec<GroupMeta>,
    pub digital_params: Vec<DigitalParamMeta>,
    pub digital_defaults: BTreeMap<String, f64>,
    pub digital_starting: BTreeMap<String, f64>,
    pub digital_formats: Vec<DigitalFormatMeta>,
    pub glitch_groups: Vec<GroupMeta>,
    pub glitch_params: Vec<GlitchParamMeta>,
    pub glitch_defaults: BTreeMap<String, f64>,
    pub howl_groups: Vec<GroupMeta>,
    pub howl_params: Vec<HowlParamMeta>,
    pub howl_defaults: BTreeMap<String, f64>,
    pub vcr_id: &'static str,
    pub vcr_tapes: Vec<VcrConditionMeta>,
    pub vcr_tape_keys: Vec<&'static str>,
    pub vcr_decks: Vec<VcrConditionMeta>,
    pub vcr_deck_keys: Vec<&'static str>,
    pub vcr_connections: Vec<VcrConditionMeta>,
    pub vcr_connection_keys: Vec<&'static str>,
}

#[derive(Serialize)]
pub struct ChoiceItem {
    pub id: String,
    pub label: String,
}

#[derive(Serialize)]
pub struct DownscalePresetItem {
    pub name: &'static str,
    pub width: u32,
}

#[derive(Serialize)]
pub struct CropRatioItem {
    pub label: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Serialize)]
pub struct CrtShaderMeta {
    pub id: &'static str,
    pub name: &'static str,
    pub source: &'static str,
    pub app_defaults: BTreeMap<String, f32>,
}

#[derive(Serialize)]
pub struct GroupMeta {
    pub id: String,
    pub label: &'static str,
}

#[derive(Serialize)]
pub struct NtscSettingMeta {
    pub name: String,
    pub label: String,
    pub description: Option<String>,
    pub kind: NtscKindMeta,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NtscKindMeta {
    Boolean,
    Percentage { logarithmic: bool },
    Int { min: i32, max: i32 },
    Float { min: f32, max: f32, logarithmic: bool },
    Enumeration { options: Vec<EnumOpt> },
    Group { children: Vec<NtscSettingMeta> },
    Section { children: Vec<NtscSettingMeta> },
}

#[derive(Serialize)]
pub struct EnumOpt {
    pub label: String,
    pub index: u32,
}

#[derive(Serialize)]
pub struct DigitalParamMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub group: String,
    pub help: &'static str,
    pub default_value: f64,
    pub step: Option<f64>,
    pub kind: ParamKindMeta,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParamKindMeta {
    Slider { min: f64, max: f64, percent: bool, unit: &'static str },
    Toggle,
    Seed,
    Choice { options: Vec<&'static str> },
}

#[derive(Serialize)]
pub struct DigitalFormatMeta {
    pub id: &'static str,
    pub name: &'static str,
    pub width: usize,
    pub blurb: &'static str,
    pub values: BTreeMap<String, f64>,
}

#[derive(Serialize)]
pub struct GlitchParamMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub group: String,
    pub section: Option<&'static str>,
    pub help: &'static str,
    pub default_value: f64,
    pub kind: ParamKindMeta,
}

/// One Screen Loop (Howlaround) camera knob, straight from upstream's
/// `howl::PARAMS` — the drag-pad coordinates arrive as sliders here (the
/// preview's green-dot drag is a later UI).
#[derive(Serialize)]
pub struct HowlParamMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub help: &'static str,
    pub default_value: f64,
    pub neutral_value: f64,
    pub kind: ParamKindMeta,
    pub position: bool,
}

#[derive(Serialize)]
pub struct VcrConditionMeta {
    pub name: &'static str,
    pub help: &'static str,
    pub values: BTreeMap<String, f64>,
}

#[derive(Clone, Serialize)]
pub struct ShaderParamMeta {
    pub name: String,
    pub description: String,
    pub initial: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub step: f32,
}

fn convert_ntsc(s: NtscSetting) -> NtscSettingMeta {
    let kind = match s.kind {
        NtscKind::Boolean => NtscKindMeta::Boolean,
        NtscKind::Percentage { logarithmic } => NtscKindMeta::Percentage { logarithmic },
        NtscKind::Int { min, max } => NtscKindMeta::Int { min, max },
        NtscKind::Float { min, max, logarithmic } => NtscKindMeta::Float { min, max, logarithmic },
        NtscKind::Enumeration { options } => NtscKindMeta::Enumeration {
            options: options.into_iter().map(|(label, index)| EnumOpt { label, index }).collect(),
        },
        NtscKind::Group { children } => NtscKindMeta::Group {
            children: children.into_iter().map(convert_ntsc).collect(),
        },
        NtscKind::Section { children } => NtscKindMeta::Section {
            children: children.into_iter().map(convert_ntsc).collect(),
        },
    };
    NtscSettingMeta { name: s.name, label: s.label, description: s.description, kind }
}

fn digital_group_id(g: DigitalGroup) -> &'static str {
    match g {
        DigitalGroup::Compression => "compression",
        DigitalGroup::Capture => "capture",
        DigitalGroup::Picture => "picture",
        DigitalGroup::Errors => "errors",
    }
}

fn glitch_group_id(g: GlitchGroup) -> &'static str {
    match g {
        GlitchGroup::Reception => "reception",
        GlitchGroup::Tape => "tape",
        GlitchGroup::Deck => "deck",
    }
}

fn convert_vcr_cond(c: &VcrCondition) -> VcrConditionMeta {
    VcrConditionMeta {
        name: c.name,
        help: c.help,
        values: c.values.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
    }
}

pub fn build_metadata() -> AppMetadata {
    let crop_ratios = std::iter::once(ntscrt_web_engine::crop::Ratio::SQUARE)
        .chain(ntscrt_web_engine::crop::Ratio::PORTRAIT)
        .chain(ntscrt_web_engine::crop::Ratio::LANDSCAPE)
        .map(|r| CropRatioItem { label: r.label(), width: r.width, height: r.height })
        .collect();

    let crt_shaders = CRT_SHADERS
        .iter()
        .map(|(id, name, source)| CrtShaderMeta {
            id,
            name,
            source,
            app_defaults: app_shader_defaults(id).into_iter().collect(),
        })
        .collect();

    let digital_groups = DigitalGroup::ALL
        .iter()
        .map(|g| GroupMeta { id: digital_group_id(*g).to_string(), label: g.label() })
        .collect();

    let digital_params = DigitalParam::all()
        .iter()
        .map(|p| DigitalParamMeta {
            id: p.id,
            label: p.label,
            group: digital_group_id(p.group).to_string(),
            help: p.help,
            default_value: p.default_value,
            step: p.step,
            kind: match p.kind {
                DigitalParamKind::Slider { min, max, percent, unit } => {
                    ParamKindMeta::Slider { min, max, percent, unit }
                }
                DigitalParamKind::Choice(opts) => ParamKindMeta::Choice { options: opts.to_vec() },
            },
        })
        .collect();

    let digital_formats = DigitalFormat::all()
        .iter()
        .map(|f| DigitalFormatMeta {
            id: f.id,
            name: f.name,
            width: f.width,
            blurb: f.blurb,
            values: f.values_map(),
        })
        .collect();

    let glitch_groups = GlitchGroup::ALL
        .iter()
        .map(|g| GroupMeta { id: glitch_group_id(*g).to_string(), label: g.label() })
        .collect();

    let glitch_params = GLITCH_PARAMS
        .iter()
        .map(|p| GlitchParamMeta {
            id: p.id,
            label: p.label,
            group: glitch_group_id(p.group).to_string(),
            section: p.section,
            help: p.help,
            default_value: p.default,
            kind: match p.kind {
                GlitchKind::Slider { min, max, percent, unit } => {
                    ParamKindMeta::Slider { min, max, percent, unit }
                }
                GlitchKind::Toggle => ParamKindMeta::Toggle,
                GlitchKind::Seed => ParamKindMeta::Seed,
                GlitchKind::Choice(opts) => ParamKindMeta::Choice { options: opts.to_vec() },
            },
        })
        .collect();

    let glitch_defaults = gparams::GlitchSettings::default().values;

    let howl_groups = HowlGroup::ALL
        .iter()
        .map(|g| GroupMeta { id: g.label().to_string(), label: g.label() })
        .collect();
    let howl_params = HowlParams
        .iter()
        .map(|p| HowlParamMeta {
            id: p.id,
            label: p.label,
            group: p.group.label(),
            help: p.help,
            default_value: p.default_value,
            neutral_value: p.neutral_value,
            kind: match p.kind {
                HowlKind::Slider { min, max, percent, unit, .. } => {
                    ParamKindMeta::Slider { min, max, percent, unit }
                }
                HowlKind::Toggle => ParamKindMeta::Toggle,
                HowlKind::Position { min, max } => {
                    ParamKindMeta::Slider { min, max, percent: false, unit: "" }
                }
            },
            position: p.is_position(),
        })
        .collect();
    let howl_defaults = HowlParam::default_values();

    AppMetadata {
        ntscrt_sha: "88298f4e6f5cad42d21736176cdf2dd7b07bae41",
        downscale_methods: DownscaleMethod::ALL
            .iter()
            .map(|m| ChoiceItem { id: m.raw().to_string(), label: m.display_name().to_string() })
            .collect(),
        downscale_presets: vec![
            DownscalePresetItem { name: "Game Boy (160px)", width: 160 },
            DownscalePresetItem { name: "NES / SNES (256px)", width: 256 },
            DownscalePresetItem { name: "N64 / PS1 (320px)", width: 320 },
            DownscalePresetItem { name: "VHS (360px)", width: 360 },
            DownscalePresetItem { name: "DVD (480px)", width: 480 },
            DownscalePresetItem { name: "VGA² (640px)", width: 640 },
            DownscalePresetItem { name: "720p (1280px)", width: 1280 },
        ],
        crop_ratios,
        crt_shaders,
        ntsc_schema: ntsc_settings().into_iter().map(convert_ntsc).collect(),
        ntsc_defaults: {
            let mut defaults = ntsc_default_values();
            // On-device stage bisect: the default Notch demodulator recovers
            // ~0 chroma on the wasm target (iq 10.8 -> 0.0 with chroma noise
            // off) while Box/OneLine/TwoLine all recover full color (~80).
            // The Notch arm's IIR filter_plane pass silently fails here, so
            // default to the Box demodulator until that upstream issue is root-caused.
            defaults.insert("chroma_demodulation".into(), Value::from(0));
            defaults
        },
        ntsc_hidden: HIDDEN_FROM_PANEL.to_vec(),
        digital_groups,
        digital_params,
        digital_defaults: DigitalParam::default_values(),
        digital_starting: DigitalParam::starting_values(),
        digital_formats,
        glitch_groups,
        glitch_params,
        glitch_defaults,
        howl_groups,
        howl_params,
        howl_defaults,
        vcr_id: VCR_ID,
        vcr_tapes: TAPES.iter().map(convert_vcr_cond).collect(),
        vcr_tape_keys: TAPE_KEYS.to_vec(),
        vcr_decks: DECKS.iter().map(convert_vcr_cond).collect(),
        vcr_deck_keys: DECK_KEYS.to_vec(),
        vcr_connections: CONNECTIONS.iter().map(convert_vcr_cond).collect(),
        vcr_connection_keys: CONNECTION_KEYS.to_vec(),
    }
}
