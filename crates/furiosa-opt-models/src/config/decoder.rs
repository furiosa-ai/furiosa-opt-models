//! The decoder schema that the transformer decoder families share: geometry, rotary part, the
//! flags their compositions hold fixed, and projection quantization requirements.

use super::scaling::{Kind, Spectrum};
use super::{
    Disabled, Literal, PerLayer, Positive, Quantization, Scheme, flattened, parse, refuse,
};
use crate::checkpoint::{Checkpoint, LoadError};
use furiosa_opt_kernels::models::decoder::{Projections, form};
use furiosa_opt_kernels::ops::rotary::PairFrequencies;
use furiosa_opt_kernels::tensor::form::nvfp4::{W4A4, W4A16};
use furiosa_opt_std::prelude::AxisName;
use serde::{Deserialize, de};
use std::{collections::BTreeMap, io, num::NonZeroUsize};

#[derive(Clone, Debug, Deserialize)]
pub struct Geometry {
    pub hidden_size: NonZeroUsize,
    #[serde(default)]
    pub intermediate_size: usize,
    pub num_hidden_layers: NonZeroUsize,
    pub num_attention_heads: NonZeroUsize,
    pub num_key_value_heads: NonZeroUsize,
    pub vocab_size: NonZeroUsize,
    pub head_dim: Option<NonZeroUsize>,
    pub rms_norm_eps: Option<f32>,
}

impl Geometry {
    pub fn head_dim(&self) -> usize {
        self.head_dim.map_or_else(
            || self.hidden_size.get() / self.num_attention_heads.get(),
            NonZeroUsize::get,
        )
    }
}

/// A decoder's configuration as Transformers' decoder configurations share it, with the fields
/// only its architecture has in `X`: the geometry every layer has, and each layer type's own.
#[derive(Debug, Deserialize)]
#[serde(
    try_from = "Written<X>",
    bound(deserialize = "X: de::DeserializeOwned")
)]
pub struct Language<X> {
    pub geometry: Geometry,
    /// Each layer's type, in layer order; empty for a decoder of one layer type.
    layer_types: Vec<String>,
    groups: BTreeMap<String, Group>,
    pub extra: X,
}

/// The attention geometry of one type of layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub num_key_value_heads: usize,
    pub head_dim: usize,
}

impl<X> Language<X> {
    /// Each layer's type, in layer order; empty for a decoder of one layer type.
    pub fn layer_types(&self) -> &[String] {
        &self.layer_types
    }

    /// The geometry of the layers of type `kind`: their own fields over the document's.
    pub fn group(&self, kind: &str) -> Group {
        self.groups.get(kind).copied().unwrap_or(Group {
            num_key_value_heads: self.geometry.num_key_value_heads.get(),
            head_dim: self.geometry.head_dim(),
        })
    }
}

/// A decoder configuration as a checkpoint writes it, in either spelling of a layer type's own
/// geometry.
#[derive(Deserialize)]
#[serde(bound(deserialize = "X: de::DeserializeOwned"))]
struct Written<X> {
    #[serde(flatten, deserialize_with = "flattened")]
    geometry: Geometry,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    per_layer_config: PerLayer,
    /// The full attention layers' own geometry as Gemma configurations wrote it before
    /// Transformers 5.15, which writes it per layer instead.
    num_global_key_value_heads: Option<usize>,
    global_head_dim: Option<usize>,
    #[serde(flatten, deserialize_with = "flattened")]
    extra: X,
}

/// The fields a type of layer may set for itself.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Own {
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
}

/// The layer type the `global_*` fields describe.
const GLOBAL: &str = "full_attention";

impl<X> TryFrom<Written<X>> for Language<X> {
    type Error = String;

    fn try_from(written: Written<X>) -> Result<Self, Self::Error> {
        if written.layer_types.is_empty() && !written.per_layer_config.is_empty() {
            return Err(refuse(
                "per_layer_config without layer_types",
                "one geometry for every layer",
            ));
        }
        let mut kinds = written.layer_types.clone();
        kinds.sort();
        kinds.dedup();
        let base = (
            written.geometry.num_key_value_heads.get(),
            written.geometry.head_dim(),
        );
        let mut groups = BTreeMap::new();
        for kind in kinds {
            let own = written
                .per_layer_config
                .of::<Own>(&written.layer_types, &kind)
                .map_err(|error| match error.kind() {
                    io::ErrorKind::Unsupported => format!("{}{error}", super::UNSUPPORTED),
                    _ => error.to_string(),
                })?;
            let global = (kind == GLOBAL)
                .then_some((written.num_global_key_value_heads, written.global_head_dim));
            let pick =
                |(name, field): (&str, &str), global: Option<usize>, own, base| match (global, own)
                {
                    (Some(global), Some(own)) if global != own => Err(format!(
                        "{name}: found {global}, but the {kind} layers' {field} is {own}"
                    )),
                    (global, own) => Ok(global.or(own).unwrap_or(base)),
                };
            let group = Group {
                num_key_value_heads: pick(
                    ("num_global_key_value_heads", "num_key_value_heads"),
                    global.and_then(|global| global.0),
                    own.as_ref().and_then(|own| own.num_key_value_heads),
                    base.0,
                )?,
                head_dim: pick(
                    ("global_head_dim", "head_dim"),
                    global.and_then(|global| global.1),
                    own.as_ref().and_then(|own| own.head_dim),
                    base.1,
                )?,
            };
            groups.insert(kind, group);
        }
        Ok(Self {
            geometry: written.geometry,
            layer_types: written.layer_types,
            groups,
            extra: written.extra,
        })
    }
}

/// A checkpoint's unscaled rotary base, for a family whose kernels hold no rescaling of its
/// frequencies: any other spectrum is refused as unsupported.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "Spectrum")]
pub struct Rotary(pub Positive);

impl TryFrom<Spectrum> for Rotary {
    type Error = String;

    fn try_from(spectrum: Spectrum) -> Result<Self, Self::Error> {
        match spectrum.kind() == Kind::Default && spectrum.fraction() == 1.0 {
            true => Ok(Self(spectrum.theta())),
            false => Err(refuse(
                format_args!(
                    "{:?} rotating {} of each head",
                    spectrum.kind(),
                    spectrum.fraction()
                ),
                "the unscaled spectrum over the whole head",
            )),
        }
    }
}

/// The feed-forward activation, which the compiled composition fixes to `S`, under either name
/// Transformers configurations give it.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(from = "Names<S>")]
pub struct Activation<const S: &'static str>;

/// The two names of a configuration's activation, each fixed to `S` when given.
#[derive(Deserialize)]
struct Names<const S: &'static str> {
    #[serde(rename = "hidden_act")]
    _act: Option<Literal<S>>,
    #[serde(rename = "hidden_activation")]
    _activation: Option<Literal<S>>,
}

impl<const S: &'static str> From<Names<S>> for Activation<S> {
    fn from(_: Names<S>) -> Self {
        Self
    }
}

/// A decoder's schema, with `R` the rotary part its kernels hold: [`Rotary`] for an unscaled
/// base, or a [`Spectrum`].
#[derive(Clone, Debug, Deserialize)]
#[serde(bound(deserialize = "R: de::DeserializeOwned"))]
pub struct Config<R = Rotary> {
    #[serde(flatten, deserialize_with = "flattened")]
    pub geometry: Geometry,
    #[serde(flatten, deserialize_with = "flattened")]
    pub rotary: R,
    #[serde(flatten, deserialize_with = "super::declared")]
    pub max_position_embeddings: NonZeroUsize,
    #[serde(flatten, deserialize_with = "flattened")]
    pub activation: Activation<"silu">,
    #[serde(default)]
    pub attention_bias: Disabled,
    #[serde(default)]
    pub mlp_bias: Disabled,
    pub tie_word_embeddings: Option<bool>,
    pub sliding_window: Option<NonZeroUsize>,
    pub quantization_config: Option<super::Quantization>,
}

impl<R> Config<R> {
    /// The context this function serves: the checkpoint's trained length, bounded by the
    /// compiled cache. A checkpoint trained longer still runs, with a shorter context.
    pub fn capacity(&self, maximum: usize) -> usize {
        self.max_position_embeddings.get().min(maximum)
    }
}

/// What a checkpoint declares about the weights its projections store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requirement {
    /// BF16 weights, which no quantization declares.
    Unquantized,
    /// Quantized weights whose form reads its scales from their tensors alone.
    Undeclared,
    /// Quantized weights that the checkpoint's `quantization_config` declares this way.
    Declared(Scheme),
}

impl Requirement {
    /// What a checkpoint declares for projections of requirements `self` and `other`: a
    /// declaration covers the projections that read none, and two different ones cannot hold.
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Declared(first), Self::Declared(second)) => {
                assert!(
                    first as isize == second as isize,
                    "projections declare different quantizations"
                );
                self
            }
            (Self::Declared(_), _) | (Self::Undeclared, Self::Unquantized) => self,
            (Self::Unquantized, _) | (Self::Undeclared, _) => other,
        }
    }

    /// Whether the weights are quantized.
    pub const fn quantized(self) -> bool {
        !matches!(self, Self::Unquantized)
    }

    /// Refuses `source` unless it holds the weights these projections read: BF16 ones if it
    /// declares no quantization, quantized ones only if a load quantizes them, else the ones it
    /// declares.
    pub fn admits(self, source: &Checkpoint) -> Result<(), LoadError> {
        const DECLARED: &str = "config.json:quantization_config";
        let declared = (source.declaration()?)
            .map(parse::<Quantization>)
            .transpose()
            .map_err(|error| {
                let (name, reason) = (DECLARED.into(), error.to_string());
                match error.kind() {
                    io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                    _ => LoadError::InvalidData { name, reason },
                }
            })?;
        let refused = |name: &str, reason: String| {
            Err(LoadError::Unsupported {
                name: name.into(),
                reason,
            })
        };
        let held = match self {
            Self::Unquantized => "BF16 projections".to_owned(),
            Self::Undeclared => "projections a load quantizes from BF16".to_owned(),
            Self::Declared(scheme) => format!("{scheme:?} projections"),
        };
        match (
            self,
            declared.map(|declared| declared.scheme),
            source.quantization(),
        ) {
            (Self::Unquantized, None, None) | (Self::Undeclared, None, Some(_)) => Ok(()),
            (Self::Declared(expected), Some(scheme), None) if expected == scheme => Ok(()),
            (Self::Declared(_), None, None) => {
                refused(DECLARED, format!("missing, the line holds {held}"))
            }
            (_, Some(scheme), _) => refused(DECLARED, format!("{scheme:?}, the line holds {held}")),
            (_, None, Some(_)) => refused(
                "quantization",
                format!("a load quantizes the checkpoint, the line holds {held}"),
            ),
            (Self::Undeclared, None, None) => refused(
                "quantization",
                format!("the checkpoint is read as stored, the line holds {held}"),
            ),
        }
    }
}

/// The checkpoint quantization requirement of a projection form or a layer's projection forms.
pub trait Required: 'static {
    const REQUIREMENT: Requirement;
}

impl Required for form::Affine {
    const REQUIREMENT: Requirement = Requirement::Unquantized;
}

impl<WholeIn: AxisName, WholeOut: AxisName> Required for form::ShardedAffine<WholeIn, WholeOut> {
    const REQUIREMENT: Requirement = Requirement::Unquantized;
}

impl Required for form::ChannelScaled {
    const REQUIREMENT: Requirement = Requirement::Undeclared;
}

impl Required for form::TokenScaled {
    const REQUIREMENT: Requirement = Requirement::Declared(Scheme::ChannelToken);
}

impl Required for form::TensorScaled {
    const REQUIREMENT: Requirement = Requirement::Declared(Scheme::Tensor);
}

impl Required for form::BlockScaled {
    const REQUIREMENT: Requirement = Requirement::Declared(Scheme::Block);
}

impl Required for form::Nvfp4 {
    const REQUIREMENT: Requirement = Requirement::Undeclared;
}

impl Required for form::Nvfp4Summed {
    const REQUIREMENT: Requirement = Requirement::Undeclared;
}

impl Required for form::Nvfp4BlockScaled<W4A4> {
    const REQUIREMENT: Requirement = Requirement::Declared(Scheme::Nvfp4);
}

impl Required for form::Nvfp4BlockScaled<W4A16> {
    const REQUIREMENT: Requirement = Requirement::Declared(Scheme::Nvfp4Bf16);
}

impl<
    Query: Required,
    Key: Required,
    Value: Required,
    Output: Required,
    Gate: Required,
    Up: Required,
    Down: Required,
> Required for Projections<Query, Key, Value, Output, Gate, Up, Down>
{
    const REQUIREMENT: Requirement = Query::REQUIREMENT
        .and(Key::REQUIREMENT)
        .and(Value::REQUIREMENT)
        .and(Output::REQUIREMENT)
        .and(Gate::REQUIREMENT)
        .and(Up::REQUIREMENT)
        .and(Down::REQUIREMENT);
}

/// Admits `source` when its quantization declaration matches projection form `P`.
pub fn admits<P: Required>(source: &Checkpoint) -> Result<(), LoadError> {
    P::REQUIREMENT.admits(source)
}

/// Binds a checkpoint rotary spectrum to a group's rotated coordinates.
pub trait RotationSpectrum: 'static {
    type Frequencies: Clone + Send;

    /// The frequencies a `Head`-wide group binds where a checkpoint's `spectrum`, `None` for
    /// layers that rotate nothing, turns them; a spectrum this rotation does not hold is refused.
    fn spectrum<Head: AxisName>(spectrum: Option<Spectrum>) -> io::Result<Self::Frequencies>;
}

impl<R: AxisName> RotationSpectrum for R {
    type Frequencies = PairFrequencies<R>;

    fn spectrum<Head: AxisName>(spectrum: Option<Spectrum>) -> io::Result<PairFrequencies<R>> {
        let spectrum = spectrum.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "found layers that rotate nothing, compiled {} rotated",
                    R::SIZE
                ),
            )
        })?;
        spectrum.bind::<Head, R>()
    }
}

#[cfg(test)]
mod tests {
    use super::super::parse;
    use super::*;
    use serde_json::json;

    /// Each layer type's geometry is its own per-layer fields over the document's, with the full
    /// layers' `global_*` spelling read as theirs; per-layer fields without layer types are refused.
    #[test]
    fn reads_each_layer_type_geometry() {
        #[derive(Debug, Deserialize)]
        struct Nothing {}
        let document = |extra: serde_json::Value| {
            let mut document = json!({
                "hidden_size": 1024, "num_hidden_layers": 2, "num_attention_heads": 8,
                "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 8,
                "layer_types": ["sliding_attention", "full_attention"],
            });
            document
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            document
        };
        let group = |heads, head_dim| Group {
            num_key_value_heads: heads,
            head_dim,
        };
        for extra in [
            json!({"per_layer_config": {"1": {"num_key_value_heads": 2, "head_dim": 256}}}),
            json!({"num_global_key_value_heads": 2, "global_head_dim": 256}),
        ] {
            let language: Language<Nothing> = parse(&document(extra)).unwrap();
            assert_eq!(language.group("sliding_attention"), group(4, 128));
            assert_eq!(language.group("full_attention"), group(2, 256));
        }
        let mut lone = document(json!({"per_layer_config": {"1": {"head_dim": 256}}}));
        lone.as_object_mut().unwrap().remove("layer_types");
        let error = parse::<Language<Nothing>>(&lone).unwrap_err();
        assert_eq!(
            (error.kind(), error.to_string()),
            (
                io::ErrorKind::Unsupported,
                "found per_layer_config without layer_types, compiled one geometry for every layer"
                    .into()
            )
        );
    }

    /// A decoder config with floating-point fields, as published checkpoints ship it, parses: the
    /// workspace's `arbitrary_precision` JSON numbers must survive the flattened parts.
    #[test]
    fn parses_published_float_fields() {
        let document = serde_json::from_str::<serde_json::Value>(
            r#"{"hidden_size": 5120, "intermediate_size": 14336, "num_hidden_layers": 40,
                "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
                "vocab_size": 131072, "rms_norm_eps": 1e-05, "rope_theta": 1000000.0,
                "max_position_embeddings": 1024000, "hidden_act": "silu"}"#,
        )
        .unwrap();
        let decoder: Config = parse(&document).unwrap();
        assert_eq!(decoder.geometry.rms_norm_eps, Some(1e-5));
        assert_eq!(decoder.rotary.0.get(), 1e6);
        assert_eq!(decoder.capacity(40960), 40960);
        assert_eq!(decoder.capacity(2048000), 1024000);
    }

    /// The activation reads under either name; another activation is unsupported under either,
    /// named by its key with the compiled one.
    #[test]
    fn reads_either_activation_name() {
        for names in [
            json!({}),
            json!({"hidden_act": "silu"}),
            json!({"hidden_activation": "silu"}),
            json!({"hidden_act": "silu", "hidden_activation": "silu"}),
        ] {
            super::super::parse::<Activation<"silu">>(&names).unwrap();
        }
        for (names, reason) in [
            (
                json!({"hidden_activation": "gelu_pytorch_tanh"}),
                r#"hidden_activation: found "gelu_pytorch_tanh", compiled "silu""#,
            ),
            (
                json!({"hidden_act": "gelu", "hidden_activation": "silu"}),
                r#"hidden_act: found "gelu", compiled "silu""#,
            ),
            (
                json!({"hidden_act": "silu", "hidden_activation": "gelu"}),
                r#"hidden_activation: found "gelu", compiled "silu""#,
            ),
        ] {
            let error = parse::<Activation<"silu">>(&names).unwrap_err();
            let refusal = (error.kind(), error.to_string());
            assert_eq!(
                refusal,
                (io::ErrorKind::Unsupported, reason.into()),
                "{names}"
            );
        }
    }

    /// A family that holds an unscaled base refuses a rescaled or partial spectrum as unsupported,
    /// in either spelling, naming the spectrum it found.
    #[test]
    fn refuses_rescaled_spectra() {
        let llama3 = json!({
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
        });
        let mut nested = llama3.clone();
        nested["rope_theta"] = json!(5e5);
        let rescaled = "Llama3(Config { factor: Positive(8.0), low: Positive(1.0), \
                        high: Positive(4.0), original: 8192 }) rotating 1";
        for (document, found) in [
            (json!({"rope_theta": 5e5, "rope_scaling": llama3}), rescaled),
            (json!({"rope_parameters": nested}), rescaled),
            (
                json!({"rope_theta": 5e5, "partial_rotary_factor": 0.5}),
                "Default rotating 0.5",
            ),
        ] {
            let error = parse::<Rotary>(&document).unwrap_err();
            let reason = format!(
                "found {found} of each head, compiled the unscaled spectrum over the whole head"
            );
            assert_eq!(
                (error.kind(), error.to_string()),
                (io::ErrorKind::Unsupported, reason),
                "{document}"
            );
        }
    }

    /// A layer requires the declaration its quantized projections read, which covers those that
    /// read none, and no declaration where none reads one; NVFP4 inputs read each way have their
    /// own.
    const _: () = {
        use form::{Affine, BlockScaled, ChannelScaled, Nvfp4, Nvfp4BlockScaled, Nvfp4Summed};
        assert!(matches!(
            <Projections<Affine, Affine, Affine, Affine, Affine> as Required>::REQUIREMENT,
            Requirement::Unquantized
        ));
        assert!(matches!(
            <Projections<ChannelScaled, ChannelScaled, ChannelScaled, ChannelScaled, Nvfp4> as Required>::REQUIREMENT,
            Requirement::Undeclared
        ));
        type Summed =
            Projections<ChannelScaled, ChannelScaled, ChannelScaled, ChannelScaled, Nvfp4Summed>;
        assert!(matches!(
            <Summed as Required>::REQUIREMENT,
            Requirement::Undeclared
        ));
        assert!(matches!(
            <Projections<Affine, Affine, Affine, Affine, Nvfp4BlockScaled> as Required>::REQUIREMENT,
            Requirement::Declared(Scheme::Nvfp4)
        ));
        assert!(matches!(
            <Projections<Affine, Affine, Affine, Affine, Nvfp4BlockScaled<W4A16>> as Required>::REQUIREMENT,
            Requirement::Declared(Scheme::Nvfp4Bf16)
        ));
        assert!(matches!(
            <Projections<ChannelScaled, BlockScaled, BlockScaled, Affine, Affine> as Required>::REQUIREMENT,
            Requirement::Declared(Scheme::Block)
        ));
    };

    /// An absent or null `quantization_config` declares BF16 weights, which BF16 projections read
    /// as stored and quantized ones only quantized at load; a declared one admits only its own
    /// forms.
    #[test]
    fn admits_absent_and_null_declarations_alike() {
        use furiosa_opt_kernels::tensor::form::fp8::Granularity;
        let directory = tempfile::tempdir().unwrap();
        let source = |declared: Option<serde_json::Value>| {
            let mut config = json!({});
            if let Some(declared) = declared {
                config["quantization_config"] = declared;
            }
            Checkpoint::new(directory.path(), Some(config)).unwrap()
        };
        let refused = |result: Result<(), LoadError>| match result {
            Err(LoadError::Unsupported { name, .. }) => name,
            other => panic!("{other:?} is not `Unsupported`"),
        };
        for stored in [source(None), source(Some(serde_json::Value::Null))] {
            let quantized = stored.quantized(Granularity::Channel).unwrap();
            assert!(Requirement::Unquantized.admits(&stored).is_ok());
            assert!(Requirement::Undeclared.admits(&quantized).is_ok());
            assert_eq!(
                refused(Requirement::Unquantized.admits(&quantized)),
                "quantization"
            );
            assert_eq!(
                refused(Requirement::Undeclared.admits(&stored)),
                "quantization"
            );
        }
        let blocks = source(Some(json!({
            "quant_method": "fp8", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128], "ignored_layers": ["lm_head"],
        })));
        let declared = "config.json:quantization_config";
        for requirement in [Requirement::Unquantized, Requirement::Undeclared] {
            assert_eq!(refused(requirement.admits(&blocks)), declared);
        }
        let block = Requirement::Declared(Scheme::Block);
        assert!(block.admits(&blocks).is_ok());
        match blocks.quantized(Granularity::Channel).err() {
            Some(LoadError::InvalidData { name, .. }) => assert_eq!(name, declared),
            other => panic!("{other:?} is not `InvalidData`"),
        }
        match Requirement::Unquantized.admits(&source(Some(json!(5)))) {
            Err(LoadError::InvalidData { name, .. }) => assert_eq!(name, declared),
            other => panic!("{other:?} is not `InvalidData`"),
        }
    }

    /// NVFP4 projections admit only the inputs they read: W4A4 ones quantized, W4A16 ones in BF16.
    #[test]
    fn admits_nvfp4_inputs_only_as_declared() {
        let directory = tempfile::tempdir().unwrap();
        let values = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
        let source = |algorithm: &str, inputs: serde_json::Value| {
            let config = json!({"quantization_config": {
                "quant_method": "modelopt", "quant_algo": algorithm, "ignore": ["lm_head"],
                "config_groups": {"group_0": {
                    "targets": ["Linear"], "weights": values, "input_activations": inputs,
                }},
            }});
            Checkpoint::new(directory.path(), Some(config)).unwrap()
        };
        let w4a4 = source("NVFP4", values.clone());
        let w4a16 = source("W4A16_NVFP4", serde_json::Value::Null);
        let quantized = <form::Nvfp4BlockScaled as Required>::REQUIREMENT;
        let bf16 = <form::Nvfp4BlockScaled<W4A16> as Required>::REQUIREMENT;
        assert!(quantized.admits(&w4a4).is_ok());
        assert!(bf16.admits(&w4a16).is_ok());
        for (requirement, source) in [(quantized, &w4a16), (bf16, &w4a4)] {
            match requirement.admits(source) {
                Err(LoadError::Unsupported { name, .. }) => {
                    assert_eq!(name, "config.json:quantization_config");
                }
                other => panic!("{other:?} is not `Unsupported`"),
            }
        }
    }

    /// An NVFP4 line refuses a checkpoint that declares no quantization, naming its scheme alone.
    #[test]
    fn refuses_undeclared_nvfp4() {
        let directory = tempfile::tempdir().unwrap();
        let source = Checkpoint::new(directory.path(), Some(serde_json::json!({}))).unwrap();
        match Requirement::Declared(Scheme::Nvfp4).admits(&source) {
            Err(LoadError::Unsupported { name, reason }) => assert_eq!(
                (name.as_str(), reason.as_str()),
                (
                    "config.json:quantization_config",
                    "missing, the line holds Nvfp4 projections"
                )
            ),
            other => panic!("{other:?} is not `Unsupported`"),
        }
    }
}
