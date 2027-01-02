//! A checkpoint's rotary spectrum: a base `theta` and the rescaling of its frequencies that
//! `rope_type` names, computed as Transformers computes them.
//!
//! A checkpoint spells one spectrum as `rope_parameters`, or as `rope_theta` beside
//! `rope_scaling`. Two spellings of one value must agree.

use crate::checkpoint::config::{Refusal, fixed, parse, positive};
use crate::rotary::PairFrequencies;
use furiosa_opt_std::prelude::{AxisName, bf16};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{f64::consts::TAU, fmt::Debug, num::NonZeroUsize};

/// One spectrum over a whole head: pair `i` turns at `theta^(-2i / head)`, rescaled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rotary {
    theta: f64,
    scaling: Scaling,
    /// The coefficient of each query's scale and the positions of one of its steps.
    temperature: Option<(f32, NonZeroUsize)>,
}

/// The rescaling of a spectrum's frequencies, as `rope_type` names it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Scaling {
    Default,
    /// Every frequency divided by `factor`.
    Linear {
        factor: f64,
    },
    /// A frequency whose wavelength exceeds `original / low` is divided by `factor`, one below
    /// `original / high` is kept, and one between blends the two.
    Llama3 {
        factor: f64,
        low: f64,
        high: f64,
        original: f64,
    },
    /// A pair that turns over `fast` times in the `original` context keeps its frequency, one under
    /// `slow` divides it by `factor`, a ramp blends; `amplitude` scales each rotation.
    Yarn {
        factor: f64,
        fast: f64,
        slow: f64,
        original: f64,
        truncate: bool,
        amplitude: f64,
    },
}

/// The fields around a spectrum's parameters.
#[derive(Deserialize)]
struct Document {
    rope_theta: Option<f64>,
    rope_parameters: Option<Map<String, Value>>,
    rope_scaling: Option<Map<String, Value>>,
    partial_rotary_factor: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
    max_position_embeddings: Option<NonZeroUsize>,
}

/// The parameters of every rescaling.
#[derive(Deserialize)]
struct Parameters {
    rope_type: Option<String>,
    #[serde(rename = "type")]
    alias: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    attention_factor: Option<f64>,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    truncate: Option<bool>,
    llama_4_scaling_beta: Option<f64>,
}

impl Rotary {
    /// The spectrum a config declares.
    pub(crate) fn read(config: &Value) -> Result<Self, Refusal> {
        let document: Document = parse(config)?;
        // Transformers 5 nests the base among the rescaling's parameters; earlier releases keep the
        // base at the top and the rescaling under its own name.
        match (&document.rope_parameters, &document.rope_scaling) {
            (Some(parameters), Some(scaling)) => {
                let spectrum = document.spectrum(parameters)?;
                match document.spectrum(scaling)? == spectrum {
                    true => Ok(spectrum),
                    false => Err(Refusal::Invalid(
                        "rope_scaling: differs from rope_parameters beside it".into(),
                    )),
                }
            }
            (Some(parameters), None) | (None, Some(parameters)) => document.spectrum(parameters),
            (None, None) => document.spectrum(&Map::new()),
        }
    }

    /// Refuses a rescaled spectrum.
    pub(crate) fn unscaled(self) -> Result<Self, Refusal> {
        fixed("rope_scaling", self.scaling, Scaling::Default).map(|()| self)
    }

    pub(crate) fn theta(self) -> f64 {
        self.theta
    }

    /// The factor of each query by its position, `1 + beta * ln(1 + floor(position / original))` in
    /// FP32 rounded to BF16, where the model scales queries.
    pub(crate) fn temperature(self) -> Option<impl Fn(usize) -> bf16 + Copy> {
        self.temperature.map(|(beta, original)| {
            move |position| {
                let steps = (position as f32 / original.get() as f32).floor();
                bf16::from_f32(1.0 + beta * (1.0 + steps).ln())
            }
        })
    }

    /// The frequency of each pair of a `Head`-wide head and the amplitude of its rotations.
    pub(crate) fn bind<Head: AxisName>(self) -> Result<PairFrequencies<Head>, Refusal> {
        let amplitude = match self.scaling {
            Scaling::Yarn { amplitude, .. } => amplitude,
            _ => 1.0,
        };
        PairFrequencies::new(&self.frequencies(Head::SIZE), amplitude)
            .map_err(|error| Refusal::Invalid(format!("rope_theta: {error}")))
    }

    fn frequencies(self, head: usize) -> Vec<f64> {
        let (theta, width) = (self.theta, head as f64);
        let rescale: Box<dyn Fn(f64, f64) -> f64> = match self.scaling {
            Scaling::Default => Box::new(|_, frequency| frequency),
            Scaling::Linear { factor } => Box::new(move |_, frequency| frequency / factor),
            Scaling::Llama3 {
                factor,
                low,
                high,
                original,
            } => Box::new(move |_, frequency| {
                let wavelength = TAU / frequency;
                if wavelength > original / low {
                    frequency / factor
                } else if wavelength < original / high {
                    frequency
                } else {
                    let blend = (original / wavelength - low) / (high - low);
                    (1.0 - blend) * frequency / factor + blend * frequency
                }
            }),
            Scaling::Yarn {
                factor,
                fast,
                slow,
                original,
                truncate,
                ..
            } => {
                // The pair at which a frequency turns `rotations` times over the original context.
                let correction = |rotations: f64| {
                    width * (original / (rotations * TAU)).ln() / (2.0 * theta.ln())
                };
                let (low, high) = match truncate {
                    true => (correction(fast).floor(), correction(slow).ceil()),
                    false => (correction(fast), correction(slow)),
                };
                let (low, high) = (low.max(0.0), high.min(width - 1.0));
                // Transformers widens an empty ramp by a thousandth of a pair.
                let high = if low == high { high + 0.001 } else { high };
                Box::new(move |pair, frequency| {
                    let kept = 1.0 - ((pair - low) / (high - low)).clamp(0.0, 1.0);
                    frequency / factor * (1.0 - kept) + frequency * kept
                })
            }
        };
        (0..head / 2)
            .map(|pair| rescale(pair as f64, theta.powf(-2.0 * pair as f64 / width)))
            .collect()
    }
}

impl Document {
    /// The spectrum `fields` describe, with the defaults around them.
    fn spectrum(&self, fields: &Map<String, Value>) -> Result<Rotary, Refusal> {
        if fields.values().any(Value::is_object) {
            return Err(Refusal::Unsupported(
                "rope_parameters: found a spectrum per layer type, compiled one for every layer"
                    .into(),
            ));
        }
        let read: Parameters = parse(&Value::Object(fields.clone()))?;
        let theta = Self::agree("rope_theta", read.rope_theta, self.rope_theta)?
            .ok_or_else(|| Refusal::Invalid("missing field `rope_theta`".into()))?;
        let fraction = Self::agree(
            "partial_rotary_factor",
            read.partial_rotary_factor,
            self.partial_rotary_factor,
        )?;
        fixed("partial_rotary_factor", fraction.unwrap_or(1.0), 1.0)?;
        let kind = match Self::agree("rope_type", read.rope_type.clone(), read.alias.clone())? {
            Some(kind) => kind,
            // Only a base and its rotated fraction stand without a kind.
            None if (fields.keys())
                .all(|key| ["rope_theta", "partial_rotary_factor"].contains(&key.as_str())) =>
            {
                "default".into()
            }
            None => {
                return Err(Refusal::Unsupported(
                    "rope_type: missing beside the parameters of a rescaling".into(),
                ));
            }
        };
        // Transformers takes the declared context where a rescaling names no trained one.
        let original = Self::agree(
            "original_max_position_embeddings",
            read.original_max_position_embeddings,
            self.original_max_position_embeddings,
        )?
        .or(self.max_position_embeddings);
        let trained = || -> Result<f64, Refusal> {
            let original = original.ok_or_else(|| {
                Refusal::Invalid("missing field `original_max_position_embeddings`".into())
            })?;
            Ok(original.get() as f64)
        };
        let temperature = match read.llama_4_scaling_beta {
            None => None,
            Some(beta) if (beta as f32).is_finite() => Some((
                beta as f32,
                original.ok_or_else(|| {
                    Refusal::Invalid("missing field `original_max_position_embeddings`".into())
                })?,
            )),
            Some(beta) => {
                return Err(Refusal::Invalid(format!(
                    "llama_4_scaling_beta: found {beta}, expected a finite FP32"
                )));
            }
        };
        let scaling = match kind.as_str() {
            "default" => Scaling::Default,
            "linear" => Scaling::Linear {
                factor: read.factor(None)?,
            },
            "llama3" => read.llama3(trained()?)?,
            "yarn" => {
                // Transformers reads a null factor as the declared context over the trained one.
                let null = fields.get("factor").is_some_and(Value::is_null);
                let implied = match (null, self.max_position_embeddings) {
                    (true, Some(declared)) => Some(declared.get() as f64 / trained()?),
                    _ => None,
                };
                read.yarn(read.factor(implied)?, trained()?)?
            }
            other => {
                return Err(Refusal::Unsupported(format!(
                    "rope_type: found {other:?}, expected default, linear, llama3 or yarn"
                )));
            }
        };
        Ok(Rotary {
            theta: positive("rope_theta", theta)?,
            scaling,
            temperature,
        })
    }

    /// The value two spellings of one field give, refusing two that differ.
    fn agree<T: PartialEq + Debug>(
        field: &str,
        nested: Option<T>,
        outer: Option<T>,
    ) -> Result<Option<T>, Refusal> {
        match (nested, outer) {
            (Some(nested), Some(outer)) if nested != outer => Err(Refusal::Invalid(format!(
                "{field}: found {nested:?} and {outer:?}"
            ))),
            (nested, outer) => Ok(nested.or(outer)),
        }
    }
}

impl Parameters {
    /// The factor of a rescaling, at least one: the one given, else the `implied`.
    fn factor(&self, implied: Option<f64>) -> Result<f64, Refusal> {
        match self.factor.or(implied) {
            Some(factor) if factor.is_finite() && factor >= 1.0 => Ok(factor),
            Some(factor) => Err(Refusal::Invalid(format!(
                "factor: found {factor}, expected >= 1"
            ))),
            None => Err(Refusal::Invalid("missing field `factor`".into())),
        }
    }

    fn llama3(&self, original: f64) -> Result<Scaling, Refusal> {
        let given = |field: &str, value: Option<f64>| match value {
            Some(value) => positive(field, value),
            None => Err(Refusal::Invalid(format!("missing field `{field}`"))),
        };
        let low = given("low_freq_factor", self.low_freq_factor)?;
        let high = given("high_freq_factor", self.high_freq_factor)?;
        match high > low {
            true => Ok(Scaling::Llama3 {
                factor: self.factor(None)?,
                low,
                high,
                original,
            }),
            false => Err(Refusal::Invalid(format!(
                "high_freq_factor: found {high}, expected > low_freq_factor {low}"
            ))),
        }
    }

    fn yarn(&self, factor: f64, original: f64) -> Result<Scaling, Refusal> {
        // Transformers reads an absent or zero value as its default.
        let nonzero = |value: Option<f64>| value.filter(|value| *value != 0.0);
        let fast = nonzero(self.beta_fast).unwrap_or(32.0);
        let slow = nonzero(self.beta_slow).unwrap_or(1.0);
        if !(fast > slow && slow > 0.0) {
            return Err(Refusal::Invalid(format!(
                "beta_fast: found {fast}, expected > beta_slow {slow} > 0"
            )));
        }
        let scale = |mscale: f64| match factor <= 1.0 {
            true => 1.0,
            false => 0.1 * mscale * factor.ln() + 1.0,
        };
        let implied = match (nonzero(self.mscale), nonzero(self.mscale_all_dim)) {
            (Some(mscale), Some(all)) => scale(mscale) / scale(all),
            _ => scale(1.0),
        };
        Ok(Scaling::Yarn {
            factor,
            fast,
            slow,
            original,
            truncate: self.truncate.unwrap_or(true),
            amplitude: positive("attention_factor", self.attention_factor.unwrap_or(implied))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::*;
    use serde_json::json;

    axes![Head = 128];

    /// YaRN parameters, with Transformers' `type` alias.
    fn yarn() -> Value {
        json!({
            "rope_type": "yarn", "type": "yarn", "factor": 16.0, "beta_fast": 32.0,
            "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
        })
    }

    /// Llama 3 rescaling at factor 16 over an 8192-token trained context.
    fn llama3() -> Value {
        json!({
            "rope_type": "llama3", "factor": 16.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
        })
    }

    /// `parameters` changed by `fields`, a null one removed, with `theta` among them.
    fn nested(mut parameters: Value, fields: Value, theta: f64) -> Value {
        let object = parameters.as_object_mut().unwrap();
        for (field, value) in fields.as_object().unwrap() {
            match value {
                Value::Null => _ = object.remove(field),
                value => _ = object.insert(field.clone(), value.clone()),
            }
        }
        object.insert("rope_theta".into(), json!(theta));
        json!({ "rope_parameters": parameters })
    }

    /// One spectrum reads alike from `rope_parameters` and from `rope_theta` beside
    /// `rope_scaling`, or from both when they agree.
    #[test]
    fn reads_one_spectrum_from_either_spelling() {
        for (parameters, theta) in [(yarn(), 1e9), (llama3(), 1e6)] {
            let flat = json!({"rope_theta": theta as u64, "rope_scaling": parameters.clone()});
            let mut both = nested(parameters, json!({}), theta);
            let spectrum = Rotary::read(&both).unwrap();
            assert_eq!(Rotary::read(&flat).unwrap(), spectrum);
            both["rope_scaling"] = both["rope_parameters"].clone();
            assert_eq!(Rotary::read(&both).unwrap(), spectrum);
            assert!(spectrum.unscaled().is_err());
        }
        let absent =
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e4, "factor": null}});
        let plain = Rotary::read(&json!({"rope_theta": 1e4})).unwrap();
        assert_eq!(Rotary::read(&absent).unwrap(), plain);
        let bound = plain.unscaled().unwrap().bind::<Head>().unwrap();
        let unscaled = PairFrequencies::<Head>::unscaled::<Head>(1e4).unwrap();
        assert_eq!(
            (bound.pairs(), bound.amplitude()),
            (unscaled.pairs(), unscaled.amplitude())
        );
    }

    /// Contradicting or out-of-range parameters are invalid, and well-formed spectra the rotary op
    /// does not hold unsupported.
    #[test]
    fn refuses_other_spectra() {
        let mut differing = nested(llama3(), json!({}), 1e6);
        differing["rope_scaling"] =
            nested(llama3(), json!({"factor": 8.0}), 1e6)["rope_parameters"].clone();
        for (document, field) in [
            (json!({}), "missing field `rope_theta`"),
            (json!({"rope_theta": 0.0}), "rope_theta"),
            (
                json!({"rope_theta": 1e6, "rope_parameters": {"rope_theta": 1e4}}),
                "rope_theta",
            ),
            (nested(yarn(), json!({"type": "llama3"}), 1e9), "rope_type"),
            (differing, "rope_scaling"),
            (
                nested(json!({"rope_type": "linear"}), json!({}), 1e4),
                "missing field `factor`",
            ),
            (
                nested(json!({"rope_type": "linear"}), json!({"factor": 0.5}), 1e4),
                "factor",
            ),
            (nested(llama3(), json!({"factor": 0.5}), 1e6), "factor"),
            (
                nested(llama3(), json!({"high_freq_factor": 1.0}), 1e6),
                "high_freq_factor",
            ),
            (nested(yarn(), json!({"factor": 0.5}), 1e6), "factor"),
            (
                nested(yarn(), json!({"factor": null}), 1e6),
                "missing field `factor`",
            ),
            (nested(yarn(), json!({"beta_fast": 1.0}), 1e6), "beta_fast"),
            (
                nested(yarn(), json!({"attention_factor": 0.0}), 1e6),
                "attention_factor",
            ),
        ] {
            match Rotary::read(&document) {
                Err(Refusal::Invalid(reason)) => {
                    assert!(reason.starts_with(field), "{document}: {reason}")
                }
                other => panic!("{document}: {other:?}"),
            }
        }
        for (document, field) in [
            (
                nested(
                    json!({"rope_type": "longrope"}),
                    json!({"factor": 2.0}),
                    1e4,
                ),
                "rope_type",
            ),
            (
                json!({"rope_theta": 1e4, "rope_scaling": {"factor": 2.0}}),
                "rope_type",
            ),
            (
                json!({"rope_theta": 1e4, "partial_rotary_factor": 0.5}),
                "partial_rotary_factor",
            ),
            (
                json!({"rope_parameters": {"full_attention": {"rope_theta": 1e4}}}),
                "rope_parameters",
            ),
        ] {
            match Rotary::read(&document) {
                Err(Refusal::Unsupported(reason)) => {
                    assert!(reason.starts_with(field), "{document}: {reason}")
                }
                other => panic!("{document}: {other:?}"),
            }
        }
    }

    /// Each pair's frequency matches Transformers 5.14's at the edges of every rescaled band.
    #[test]
    fn matches_transformers_frequencies() {
        let cases: [(Value, &[(usize, f64)]); 4] = [
            (
                nested(
                    json!({"rope_type": "linear", "factor": 4.0}),
                    json!({}),
                    5e5,
                ),
                &[
                    (0, 2.5e-1),
                    (1, 2.036543041e-1),
                    (31, 4.340116866e-4),
                    (63, 6.137851756e-7),
                ],
            ),
            (
                nested(yarn(), json!({}), 1e9),
                &[
                    (0, 1.0),
                    (1, 7.233941555e-1),
                    (13, 1.485508028e-2),
                    (14, 9.906540625e-3),
                    (19, 1.130899298e-3),
                    (24, 5.930106272e-5),
                    (25, 1.906579928e-5),
                    (63, 8.639826354e-11),
                ],
            ),
            (
                nested(llama3(), json!({}), 1e6),
                &[
                    (0, 1.0),
                    (1, 8.058422208e-1),
                    (26, 3.651741426e-3),
                    (27, 2.792574232e-3),
                    (30, 5.812029121e-4),
                    (33, 6.312134065e-5),
                    (34, 4.058635386e-5),
                    (63, 7.755861020e-8),
                ],
            ),
            (
                nested(llama3(), json!({"factor": 8.0}), 5e5),
                &[
                    (0, 1.0),
                    (1, 8.146172166e-1),
                    (30, 1.371893683e-3),
                    (31, 8.567514597e-4),
                    (35, 9.556212171e-5),
                    (63, 3.068925878e-7),
                ],
            ),
        ];
        for (document, golden) in cases {
            let frequencies = Rotary::read(&document).unwrap().frequencies(Head::SIZE);
            for &(pair, expected) in golden {
                // Transformers computes the frequencies in FP32.
                let error = (frequencies[pair] - expected).abs() / expected;
                assert!(
                    error <= 1e-6,
                    "{document} pair {pair}: {}",
                    frequencies[pair]
                );
            }
        }
    }

    /// A YaRN spectrum binds Transformers' attention factor as its amplitude: given, implied by its
    /// two mscales or by its factor alone.
    #[test]
    fn binds_yarn_attention_factors() {
        for (fields, amplitude) in [
            (json!({}), 1.0),
            (json!({"attention_factor": 0.9}), 0.9),
            (
                json!({"mscale": null, "mscale_all_dim": null}),
                1.277_258_872,
            ),
            (json!({"mscale": 0.707}), 0.936_397_506),
        ] {
            let spectrum = Rotary::read(&nested(yarn(), fields.clone(), 1e9)).unwrap();
            let bound = f64::from(spectrum.bind::<Head>().unwrap().amplitude());
            assert!((bound - amplitude).abs() <= 1e-7, "{fields}: {bound}");
        }
    }

    /// The trained context defaults to the declared one, and a null YaRN factor to their ratio.
    #[test]
    fn defaults_as_transformers_reads_the_config() {
        let declared = |parameters: Value| {
            let document = json!({
                "rope_theta": 1e6, "max_position_embeddings": 131072, "rope_parameters": parameters,
            });
            Rotary::read(&document).unwrap()
        };
        let yarn = |factor: Value, original: Value| {
            declared(json!({
                "rope_type": "yarn", "factor": factor, "original_max_position_embeddings": original,
            }))
        };
        assert_eq!(
            yarn(json!(4.0), Value::Null),
            yarn(json!(4.0), json!(131072))
        );
        assert_eq!(
            yarn(Value::Null, json!(32768)),
            yarn(json!(4.0), json!(32768))
        );
        assert_eq!(
            yarn(Value::Null, Value::Null),
            yarn(json!(1.0), json!(131072))
        );
        let implied = yarn(json!(4.0), Value::Null).frequencies(Head::SIZE);
        for (pair, expected) in [(13, 6.04296438395977e-2), (31, 1.186190522275865e-3)] {
            let error = (implied[pair] - expected).abs() / expected;
            assert!(error <= 1e-6, "pair {pair}: {}", implied[pair]);
        }
    }
}
