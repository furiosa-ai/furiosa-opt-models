//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! decoder root structs and config-derived rotary tables.

use std::marker::PhantomData;

use furiosa_opt_kernels::Optimized;
use furiosa_opt_kernels::models::decoder::{
    BaseModel, Decode, ForCausalLM, ForSequenceClassification, GatheredLogits, Geometry, HeadNorm,
    Over, Positions, ProjectedHeads, Rotations, Scaled, form, llama, qwen3,
};
use furiosa_opt_kernels::ops::functional::rotary::group::{InputHalf, OutputHalf};
use furiosa_opt_kernels::ops::functional::rotary::{self, SplitHalf};
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::config;
use crate::checkpoint::config::scaling::{Rope, TEMPERATURE};
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{Children, Load, Loader};
use crate::tensor::Source;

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
    In<Space> = ForCausalLM<G, Inner::In<Space>, Head::In<Space>, P>;
    ForCausalLM::new { model: Inner, lm_head: Head }
}

parameters! {
    [Body, Rotary; G: Geometry, P] BaseModel<G, Body, Rotary, P>;
    In<Space> = BaseModel<G, Body::In<Space>, Rotary::In<Space>, P>;
    BaseModel::new { body: Body = "", rotary_emb: Rotary }
}

parameters! {
    [Inner, Score; G: Geometry, P] ForSequenceClassification<G, Inner, Score, P>;
    In<Space> = ForSequenceClassification<G, Inner::In<Space>, Score::In<Space>, P>;
    ForSequenceClassification::new { model: Inner, score: Score }
}

parameters! {
    [Projection; P] GatheredLogits<Projection, P>;
    In<Space> = GatheredLogits<Projection::In<Space>, P>;
    GatheredLogits::new { projection: Projection = "" }
}

parameters! {
    [Projection; View] ProjectedHeads<Projection, View>;
    In<Space> = ProjectedHeads<Projection::In<Space>, View>;
    ProjectedHeads::new { projection: Projection = "" }
}

/// The norm of the heads that `*_proj` projects loads as the `*_norm` beside it.
impl<Heads: Load, Norm: Load> Load for HeadNorm<Heads, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let name = l.name();
            let own = name.rsplit('.').next().unwrap_or_default();
            let beside = own.replace("_proj", "_norm");
            let mut children = Children::default();
            let heads = children.ask(l.field("heads", "", Heads::load))?;
            let norm = children.ask(l.field("norm", "", |l| l.beside(&beside, Norm::load)))?;
            children
                .node(heads.zip(norm))
                .map(|(heads, norm)| Self { heads, norm })
        })
    }
}

leaves! {
    HeadNorm<Heads, Norm> { heads: Heads, norm: Norm }
}

parameters! {
    Scaled<Op> { 0: Op = "" }
}

parameters! {
    Optimized<Inner> { 0: Inner = "" }
}

// llama::nvfp4::Calibration & ForCausalLM

type Nvfp4Inner<X> = ForCausalLM<
    llama::nvfp4::Size<"8B">,
    Over<llama::nvfp4::Size<"8B">, llama::nvfp4::Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
    qwen3::LmHead<llama::nvfp4::Size<"8B">, X>,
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

impl<Space: Memory> Load for llama::nvfp4::ForCausalLM<Space>
where
    Nvfp4Inner<Space>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let model = children.ask(l.field("model", "", Nvfp4Inner::<Space>::load))?;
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
    In<Space> = llama::nvfp4::ForCausalLM<Space>;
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
        let table: Table<Size<"14B">> = load_at(checkpoint().view(), "").unwrap();
        let table = table.frequency.read().unwrap().into_vec();
        let (row, positions) = (2 * Head::SIZE, Positions::<Size<"14B">>::SIZE);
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
