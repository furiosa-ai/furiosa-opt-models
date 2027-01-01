//! [`Load`] implementations for decoder root structs and config-derived rotary tables.

use crate::Error;
use crate::checkpoint::config::common::rotary::Rotary;
use crate::checkpoint::config::{Refusal, fixed};
use crate::checkpoint::load::quantization::nvfp4;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::decoder::{
    Config, ForCausalLM, Head, HeadNorm, Positions, Rotations,
};
use furiosa_opt_kernels::modules::rotary::{InputHalf, OutputHalf, Rotary as RotaryModule, Row};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_std::prelude::*;

// ForCausalLM

impl<const C: Config, Inner: Load, Logits: Load, const TIED: bool> Load
    for ForCausalLM<C, Inner, Logits, TIED>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let targets: &[&str] = match TIED {
            true => &["model.embed_tokens"],
            false => &[],
        };
        loader.strict(|l| {
            l.share(targets, |l| {
                let mut children = Children::default();
                let model = children.ask(l.field("model", Inner::load))?;
                let lm_head = children.ask({
                    let check = match l.is_optional() {
                        true => Ok(()),
                        false => tying(l, TIED),
                    };
                    check.and_then(|()| match TIED {
                        true => l.tied("lm_head", "model.embed_tokens", Logits::load),
                        false => l.field("lm_head", Logits::load),
                    })
                })?;
                let scheme = &l.document().1["quantization_config"]["kv_cache_scheme"];
                let scales = children.ask(match (l.is_optional(), scheme.is_null()) {
                    (true, _) => l.optional(|l| cache_scales(l, C.layers)).map(drop),
                    (false, true) => Ok(()),
                    (false, false) => cache_scales(l, C.layers),
                })?;
                children
                    .node(model.zip(lm_head).zip(scales))
                    .map(|((model, lm_head), ())| Self::new(model, lm_head))
            })
        })
    }
}

/// Refuses a config whose `tie_word_embeddings` is not `tied`, which the model type fixes.
fn tying(loader: &mut Loader<'_>, tied: bool) -> Result<(), Error> {
    let (name, value) = loader.config_value("tie_word_embeddings")?;
    let invalid = |reason: String| Error::InvalidData { name, reason };
    match value.as_bool() {
        Some(actual) if actual == tied => Ok(()),
        Some(actual) => Err(invalid(format!("{actual}, the model type ties: {tied}"))),
        None => Err(invalid(format!("{value} is not a boolean"))),
    }
}

// HeadNorm

/// The norm of `q_proj`'s heads is stored beside it, as `q_norm`.
impl<Heads: Load, Norm: Load> Load for HeadNorm<Heads, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let name = l.name();
            let own = name.rsplit('.').next().unwrap_or_default();
            let beside = own.replace("_proj", "_norm");
            let mut children = Children::default();
            let heads = children.ask(Heads::load(l))?;
            let norm = children.ask(l.beside(&beside, Norm::load))?;
            children
                .node(heads.zip(norm))
                .map(|(heads, norm)| Self { heads, norm })
        })
    }
}

/// The scales of the cached keys and values of each of `layers`, checked and dropped: no decoder
/// over the paged cache quantizes it.
fn cache_scales(loader: &mut Loader<'_>, layers: usize) -> Result<(), Error> {
    let mut children = Children::default();
    let mut read = Some(());
    for layer in 0..layers {
        for (kind, leaf) in [("k", "k_scale"), ("v", "v_scale")] {
            let path = format!("model.layers.{layer}.self_attn.{kind}_proj");
            let scale = loader.field(&path, |l| nvfp4::scales(l, [leaf]).map(drop));
            read = children.ask(scale)?.and(read);
        }
    }
    children.node(read)
}

// Config-derived Rotary table

/// Every position's rotation, then where the queries are tempered every one times its temperature;
/// an update, which has no config, leaves the table out.
impl<const C: Config> Load
    for RotaryModule<
        Head,
        Head,
        bf16,
        Chip,
        Source<
            bf16,
            Chip,
            m![{ Symbol<Rotations<C>> }, { Symbol<Row<Head>> }, OutputHalf, InputHalf],
        >,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let table = |frequency: Option<Reader<Vec<bf16>>>| {
            Self::with(Source::parsed(vec![frequency], None))
        };
        loader.strict(|l| {
            if l.is_optional() {
                return Ok(table(None));
            }
            let (name, config) = l.document();
            let refused = |refusal: Refusal| refusal.at(name);
            let spectrum = Rotary::read(config).map_err(refused)?;
            let frequencies = spectrum.bind::<Head>().map_err(refused)?;
            let temperature = spectrum.temperature();
            let tempered = temperature.is_some();
            fixed("llama_4_scaling_beta", tempered, C.tempered).map_err(refused)?;
            let values = Reader::new(move || {
                let amplitude = f64::from(frequencies.amplitude());
                let pairs = frequencies.pairs();
                let positions = 0..Positions::<C>::SIZE;
                let queries = temperature.into_iter().flat_map(|temperature| {
                    (positions.clone()).map(move |at| (at, f64::from(temperature(at).to_f32())))
                });
                let rows = positions.clone().map(|at| (at, 1.0)).chain(queries);
                let table = rows.flat_map(|(position, scale)| {
                    pairs.iter().flat_map(move |&frequency| {
                        let (sin, cos) = f64::from(position as f32 * frequency).sin_cos();
                        [cos, -sin, sin, cos]
                            .map(|value| bf16::from_f32((scale * amplitude * value) as f32))
                    })
                });
                Ok(table.collect::<Vec<_>>().repeat(Chip::SIZE))
            });
            Ok(table(Some(values)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::load::test::values;
    use crate::checkpoint::{Checkpoint, Loader};
    use furiosa_opt_kernels::models::decoder::mistral3;
    use furiosa_opt_kernels::models::decoder::qwen3::QWEN3_8B;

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

    type Loaded<const C: Config> = RotaryModule<
        Head,
        Head,
        bf16,
        Chip,
        Source<
            bf16,
            Chip,
            m![{ Symbol<Rotations<C>> }, { Symbol<Row<Head>> }, OutputHalf, InputHalf],
        >,
    >;

    /// A query's rotation is its key's times `1 + 0.1 * ln(1 + floor(position / 16384))`.
    #[test]
    fn tempers_the_rotation_of_queries_alone() {
        let table: Loaded<{ mistral3::CONFIG }> = Loader::new(&checkpoint()).load_at("").unwrap();
        let table = values(&table.table);
        let (row, positions) = (2 * Head::SIZE, Positions::<{ mistral3::CONFIG }>::SIZE);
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
        let table = Loader::new(&checkpoint()).load_at::<Loaded<QWEN3_8B>>("");
        assert!(matches!(table, Err(Error::Unsupported { .. })));
    }
}
