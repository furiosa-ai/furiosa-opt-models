//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! decoder root structs and config-derived rotary/paging tables.

use std::f32::consts::FRAC_PI_2;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

use furiosa_opt_kernels::models::decoder::catalog::{Geometry, Model};
use furiosa_opt_kernels::models::decoder::{
    Decode, ForCausalLM, ForSequenceClassification, GatheredLogits, HeadNorm, Over, Positions,
    ProjectedHeads, Rotations, Scaled, Scheduled, form, llama, qwen3,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
use furiosa_opt_kernels::ops::functional::attention::table::BlockIndex;
use furiosa_opt_kernels::ops::functional::rotary::group::{InputHalf, OutputHalf};
use furiosa_opt_kernels::ops::functional::rotary::{
    self, Coefficients, Component, PairFrequencies, SplitHalf,
};
use furiosa_opt_kernels::tensor::mapping::Packets;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use crate::Error;
use crate::checkpoint::config;
use crate::checkpoint::config::scaling::{Rope, Spectrum, TEMPERATURE};
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{Children, Load, Loader};
use crate::tensor::{Delta, Lazy, Source};

// ForCausalLM

impl<G: Geometry, Inner: Load, Head: Load, P> Load for ForCausalLM<G, Inner, Head, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let targets: &[&str] = match G::TIED_EMBEDDINGS {
            true => &["model.embed_tokens"],
            false => &[],
        };
        loader.strict(|l| {
            l.ties(targets, |l| {
                let mut children = Children::default();
                let model = children.ask(l.field("model", "model", Inner::load))?;
                let lm_head = children.ask({
                    let check = match l.is_optional() {
                        true => Ok(()),
                        false => l.tying("tie_word_embeddings", G::TIED_EMBEDDINGS),
                    };
                    check.and_then(|()| match G::TIED_EMBEDDINGS {
                        true => l.tied("lm_head", "lm_head", "model.embed_tokens", Head::load),
                        false => l.field("lm_head", "lm_head", Head::load),
                    })
                })?;
                children
                    .node(model.zip(lm_head))
                    .map(|(model, lm_head)| Self::new(model, lm_head))
            })
        })
    }
}

leaves! {
    [Inner, Head; G: Geometry, P] ForCausalLM<G, Inner, Head, P>;
    In<X> = ForCausalLM<G, Inner::In<X>, Head::In<X>, P>;
    ForCausalLM::new { model: Inner, lm_head: Head }
}

parameters! {
    [Body, Rotary; G: Geometry, P] Model<G, Body, Rotary, P>;
    In<X> = Model<G, Body::In<X>, Rotary::In<X>, P>;
    Model::new { body: Body = "", rotary_emb: Rotary }
}

parameters! {
    [Inner, Score; G: Geometry, P] ForSequenceClassification<G, Inner, Score, P>;
    In<X> = ForSequenceClassification<G, Inner::In<X>, Score::In<X>, P>;
    ForSequenceClassification::new { model: Inner, score: Score }
}

parameters! {
    [Projection; P] GatheredLogits<Projection, P>;
    In<X> = GatheredLogits<Projection::In<X>, P>;
    GatheredLogits::new { projection: Projection = "" }
}

parameters! {
    [Projection; View] ProjectedHeads<Projection, View>;
    In<X> = ProjectedHeads<Projection::In<X>, View>;
    ProjectedHeads::new { projection: Projection = "" }
}

parameters! {
    HeadNorm<Heads, Norm> { heads: Heads = "", norm: Norm = "" }
}

parameters! {
    Scaled<Op> { 0: Op = "" }
}

parameters! {
    Scheduled<Inner> { model: Inner = "" }
}

parameters! {
    qwen3::fp8::ForCausalLM<Inner> { model: Inner = "" }
}

parameters! {
    llama::fp8::ForCausalLM<Inner> { model: Inner = "" }
}

// llama::nvfp4::Calibration & ForCausalLM

type Nvfp4Inner<X> = ForCausalLM<
    llama::nvfp4::Size,
    Over<llama::nvfp4::Size, llama::nvfp4::Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
    qwen3::LmHead<llama::nvfp4::Size, X>,
    form::Nvfp4BlockScaled<W4A16>,
>;

fn validate_calibration(loader: &mut Loader<'_>) -> Result<llama::nvfp4::Calibration, Error> {
    let mut children = Children::default();
    let mut all_ok = true;
    for layer in 0..llama::nvfp4::DEPTH {
        for (kind, leaf) in [("k", "k_scale"), ("v", "v_scale")] {
            let path = format!("model.layers.{layer}.self_attn.{kind}_proj");
            let read = loader.field("cache", &path, |l| nvfp4_scales(l, [leaf]).map(drop));
            if children.ask(read)?.is_none() {
                all_ok = false;
            }
        }
    }
    children.node(all_ok.then_some(llama::nvfp4::Calibration))
}

impl Load for llama::nvfp4::Calibration {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| match l.is_optional() {
            true => l.optional(validate_calibration).map(|_| Self),
            false => validate_calibration(l),
        })
    }
}

leaves! {
    llama::nvfp4::Calibration => Self,
}

impl<X: Memory> Load for llama::nvfp4::ForCausalLM<X>
where
    Nvfp4Inner<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let model = children.ask(l.field("model", "", Nvfp4Inner::<X>::load))?;
            let calibration =
                children.ask(l.field("calibration", "", llama::nvfp4::Calibration::load))?;
            children
                .node(model.zip(calibration))
                .map(|(model, calibration)| Self { model, calibration })
        })
    }
}

leaves! {
    [] llama::nvfp4::ForCausalLM<Hbm>;
    In<X> = llama::nvfp4::ForCausalLM<X>;
    { model: Nvfp4Inner<Hbm>, calibration: llama::nvfp4::Calibration }
}

// Config-derived SplitHalf rotary table

impl<Head: AxisName, S: Decode + 'static> Load
    for SplitHalf<
        Head,
        Source<
            bf16,
            Chip,
            m![{ Symbol<Rotations<S>> }, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf],
        >,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let Rope {
                spectrum,
                temperature,
            } = config::parse(l.source().config()).map_err(config::refusal_load)?;
            if temperature.is_some() != S::TEMPERED {
                return Err(Error::Unsupported {
                    name: format!("config.json:{TEMPERATURE}"),
                    reason: format!("found {temperature:?}, compiled tempered: {}", S::TEMPERED),
                });
            }
            let frequencies = spectrum
                .bind::<Head, Head>()
                .map_err(config::refusal_load)?;
            let frequency = l.field("frequency", "", |_| {
                Source::new(move || {
                    let amplitude = f64::from(frequencies.amplitude());
                    let pairs = frequencies.pairs();
                    let positions = 0..Positions::<S>::SIZE;
                    let tempered = temperature.into_iter().flat_map(|temperature| {
                        (positions.clone())
                            .map(move |at| (at, f64::from(temperature.at(at).to_f32())))
                    });
                    let rows = (positions.clone().map(|at| (at, 1.0))).chain(tempered);
                    let table = rows.flat_map(|(position, scale)| {
                        pairs.iter().flat_map(move |&frequency| {
                            let (sin, cos) = f64::from(position as f32 * frequency).sin_cos();
                            [cos, -sin, sin, cos]
                                .map(|value| bf16::from_f32((scale * amplitude * value) as f32))
                        })
                    });
                    Ok(HostTensor::from_vec(
                        table.collect::<Vec<_>>().repeat(Chip::SIZE),
                    ))
                })
            });
            Ok(Self {
                frequency,
                head: PhantomData,
            })
        })
    }
}

impl<Head: AxisName, S: Decode + 'static> Load
    for SplitHalf<
        Head,
        Option<
            Source<
                bf16,
                Chip,
                m![{ Symbol<Rotations<S>> }, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf],
            >,
        >,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|_| {
            Ok(Self {
                frequency: None,
                head: PhantomData,
            })
        })
    }
}

// Config-derived key_value::Paging constants

fn paging_spectrum<Head: AxisName, Rotated: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<(PairFrequencies<Rotated>, usize), Error> {
    #[derive(Deserialize)]
    struct Trained {
        max_position_embeddings: NonZeroUsize,
    }
    let document = loader.source().config();
    let spectrum: Spectrum = config::parse(document).map_err(config::refusal_load)?;
    let trained: Trained = config::parse(document).map_err(config::refusal_load)?;
    let frequencies = spectrum
        .bind::<Head, Rotated>()
        .map_err(config::refusal_load)?;
    let positions = spectrum.context(trained.max_position_embeddings);
    Ok((frequencies, positions))
}

fn paging_halves<Rotated: AxisName, Chips: M>(first: f32, second: f32) -> Vec<f32> {
    (0..Rotated::SIZE)
        .map(|index| match index < Rotated::SIZE / 2 {
            true => first,
            false => second,
        })
        .collect::<Vec<_>>()
        .repeat(Chips::SIZE)
}

fn paging_windows<Rows: AxisName, Windows: AxisName, Chips: M>(
    value: impl Fn(usize) -> i32,
) -> Vec<i32> {
    let lanes = <Packets<Rows> as M>::SIZE;
    (0..Windows::SIZE * lanes)
        .map(|at| match at % lanes < Rows::SIZE {
            true => value(at / lanes),
            false => 0,
        })
        .collect::<Vec<_>>()
        .repeat(Chips::SIZE)
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    Chips: M + 'static,
    Rotated: AxisName,
> Load for key_value::Paging<Heads, Head, Rows, Windows, D, Lazy, Chips, Rotated>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const { assert!(Rotated::SIZE > 0 && Rotated::SIZE.is_multiple_of(16)) };
        loader.strict(|l| {
            let (frequencies, positions) = paging_spectrum::<Head, Rotated>(l)?;
            let window = positions.min(Windows::SIZE * Cache::SIZE);
            if window == 0 || window >= 1 << 24 {
                return Err(Error::InvalidData {
                    name: l.path(),
                    reason: format!("{positions} positions are no paged context extent"),
                });
            }
            let amplitude = frequencies.amplitude();
            let coefficients = l.field("coefficients", "coefficients", |l| {
                let low = l.field("low", "low", |l| {
                    let phase = l.field("phase", "phase", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                FRAC_PI_2, 0.0,
                            )))
                        })
                    });
                    let sign = l.field("sign", "sign", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                1.0, 1.0,
                            )))
                        })
                    });
                    Component { phase, sign }
                });
                let high = l.field("high", "high", |l| {
                    let phase = l.field("phase", "phase", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                0.0, FRAC_PI_2,
                            )))
                        })
                    });
                    let sign = l.field("sign", "sign", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                -1.0, 1.0,
                            )))
                        })
                    });
                    Component { phase, sign }
                });
                let amplitude = l.field("amplitude", "amplitude", |_| {
                    Source::new(move || {
                        Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                            amplitude, amplitude,
                        )))
                    })
                });
                Coefficients {
                    low,
                    high,
                    amplitude,
                    shape: PhantomData,
                }
            });
            let frequencies = l.field("frequencies", "frequencies", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        frequencies.coordinates().repeat(Rows::SIZE * Chips::SIZE),
                    ))
                })
            });
            let window = l.field("window", "window", |_| {
                Source::new(move || Ok(HostTensor::from_vec(vec![window as i32; Chips::SIZE])))
            });
            let starts = l.field("starts", "starts", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        paging_windows::<Rows, Windows, Chips>(|w| -((w * Cache::SIZE) as i32)),
                    ))
                })
            });
            let block = (BlockIndex::SIZE * size_of::<i32>()) as i32;
            let rows = l.field("rows", "rows", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        paging_windows::<Rows, Windows, Chips>(|w| w as i32 * block),
                    ))
                })
            });
            let zeros = l.field("zeros", "zeros", |_| {
                Source::new(move || Ok(HostTensor::from_vec(vec![0i32; Rows::SIZE * Chips::SIZE])))
            });
            let slots = l.field("slots", "slots", |_| {
                Source::new(move || {
                    let values: Vec<f32> = (0..Chips::SIZE * Rows::SIZE * Cache::SIZE)
                        .map(|at| (at % Cache::SIZE) as f32 + 0.5)
                        .collect();
                    Ok(HostTensor::from_vec(values))
                })
            });
            Ok(Self {
                frequencies,
                coefficients,
                window,
                starts,
                rows,
                zeros,
                slots,
                shape: PhantomData,
            })
        })
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    Chips: M + 'static,
    Rotated: AxisName,
> Load for key_value::Paging<Heads, Head, Rows, Windows, D, Delta, Chips, Rotated>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|_| {
            Ok(Self {
                frequencies: None,
                coefficients: Coefficients {
                    low: Component {
                        phase: None,
                        sign: None,
                    },
                    high: Component {
                        phase: None,
                        sign: None,
                    },
                    amplitude: None,
                    shape: PhantomData,
                },
                window: None,
                starts: None,
                rows: None,
                zeros: None,
                slots: None,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [
        ;
        Heads: AxisName, Head: AxisName, Rows: AxisName, Windows: AxisName, D, Chips: M + 'static,
        Rotated: AxisName,
    ]
    key_value::Paging<Heads, Head, Rows, Windows, D, Hbm, Chips, Rotated>;
    In<X> = key_value::Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated>;
    {
        coefficients: Coefficients<Rotated, Chips, HbmTensor<f32, Chips, m![Rotated]>>,
        frequencies: HbmTensor<f32, Chips, m![Rows, Rotated]>,
        window: HbmTensor<i32, Chips, m![1]>,
        starts: HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]>,
        rows: HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]>,
        zeros: HbmTensor<i32, Chips, m![Rows]>,
        slots: HbmTensor<f32, Chips, m![Rows, Cache]>;
        shape: PhantomData,
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_kernels::models::decoder::mistral::ministral::Size;
    use furiosa_opt_kernels::models::decoder::{Head, qwen3};

    use super::*;
    use crate::checkpoint::{Checkpoint, load_at};

    type Table<S> = SplitHalf<
        Head,
        Source<
            bf16,
            Chip,
            m![{ Symbol<Rotations<S>> }, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf],
        >,
    >;

    fn checkpoint() -> Checkpoint {
        let config = serde_json::json!({
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1,
                "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
                "rope_theta": 1000000000.0, "rope_type": "yarn",
            },
        });
        Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        }
    }

    /// A query's rotation is its key's times `1 + 0.1 * ln(1 + floor(position / 16384))`.
    #[test]
    fn tempers_the_rotation_of_queries_alone() {
        let table: Table<Size> = load_at(checkpoint().view(), "").unwrap();
        let host = table.frequency.to_host().unwrap();
        let host = std::sync::Arc::try_unwrap(host).unwrap_or_else(|_| panic!("unshared"));
        let table = host.into_vec();
        let (row, positions) = (2 * Head::SIZE, Positions::<Size>::SIZE);
        assert_eq!(table.len(), 2 * positions * row);
        for (position, temperature) in [
            (0, 1.0),
            (16383, 1.0),
            (16384, 1.069_314_7),
            (40000, 1.109_861_2),
            (131071, 1.207_944_2_f32),
        ] {
            let at = |position: usize| &table[position * row..][..row];
            for (key, query) in at(position).iter().zip(at(positions + position)) {
                let (key, query) = (key.to_f32(), query.to_f32());
                // Each side rounds to BF16, eight bits of significand, and so does the temperature.
                assert!(
                    (query - temperature * key).abs() <= 0.0121 * key.abs(),
                    "{position}: {query} of {key}"
                );
            }
        }
    }

    /// A size of unscaled queries refuses a config that scales them.
    #[test]
    fn refuses_a_temperature_its_size_does_not_compile() {
        let table = load_at::<Table<qwen3::Size<"8B">>>(checkpoint().view(), "");
        assert!(matches!(table, Err(Error::Unsupported { .. })));
    }
}
