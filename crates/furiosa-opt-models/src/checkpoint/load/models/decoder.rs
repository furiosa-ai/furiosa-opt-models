//! [`Load`] implementations for decoder root structs and config-derived rotary tables.

use crate::Error;
use crate::checkpoint::config::common::rotary::Rotary;
use crate::checkpoint::config::{Refusal, fixed};
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::kernels::rotary;
use furiosa_opt_kernels::kernels::rotary::group::{InputHalf, OutputHalf};
use furiosa_opt_kernels::models::decoder::{
    Config, ForCausalLM, Head, HeadNorm, Positions, Rotations,
};
use furiosa_opt_kernels::modules::rotary::SplitHalf;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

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
            l.ties(targets, |l| {
                let mut children = Children::default();
                let model = children.ask(l.field("model", "model", Inner::load))?;
                let lm_head = children.ask({
                    let check = match l.is_optional() {
                        true => Ok(()),
                        false => l.tying("tie_word_embeddings", TIED),
                    };
                    check.and_then(|()| match TIED {
                        true => l.tied("lm_head", "lm_head", "model.embed_tokens", Logits::load),
                        false => l.field("lm_head", "lm_head", Logits::load),
                    })
                })?;
                let scheme = &l.source().config()["quantization_config"]["kv_cache_scheme"];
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

// HeadNorm

/// The norm of `q_proj`'s heads is stored beside it, as `q_norm`.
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

/// The scales of the cached keys and values of each of `layers`, checked and dropped: no decoder
/// over the paged cache quantizes it.
fn cache_scales(loader: &mut Loader<'_>, layers: usize) -> Result<(), Error> {
    let mut children = Children::default();
    let mut read = Some(());
    for layer in 0..layers {
        for (kind, leaf) in [("k", "k_scale"), ("v", "v_scale")] {
            let path = format!("model.layers.{layer}.self_attn.{kind}_proj");
            let scale = loader.field("cache", &path, |l| nvfp4_scales(l, [leaf]).map(drop));
            read = children.ask(scale)?.and(read);
        }
    }
    children.node(read)
}

// Config-derived SplitHalf rotary table

/// The table a load reads for dimensions `C`.
type Table<const C: Config> = m![
    { Symbol<Rotations<C>> },
    { Symbol<rotary::Row<Head>> },
    OutputHalf,
    InputHalf
];

/// Every position's rotation, then where the queries are tempered every one times its temperature.
impl<const C: Config> Load for SplitHalf<Head, Source<bf16, Chip, Table<C>>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let source = l.source();
            let refused = |refusal: Refusal| refusal.at(source.config_name());
            let spectrum = Rotary::read(source.config()).map_err(refused)?;
            let frequencies = spectrum.bind::<Head>().map_err(refused)?;
            let temperature = spectrum.temperature();
            let tempered = temperature.is_some();
            fixed("llama_4_scaling_beta", tempered, C.tempered).map_err(refused)?;
            let table = Reader::new(move || {
                let amplitude = f64::from(frequencies.amplitude());
                let pairs = frequencies.pairs();
                let positions = 0..Positions::<C>::SIZE;
                let queries = temperature.into_iter().flat_map(|temperature| {
                    (positions.clone()).map(move |at| (at, f64::from(temperature.at(at).to_f32())))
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
            Ok(Self {
                frequency: Source::new([Some(table.bytes())]),
                head: PhantomData,
            })
        })
    }
}

impl<const C: Config> Load for SplitHalf<Head, Option<Source<bf16, Chip, Table<C>>>> {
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
    use super::*;
    use crate::checkpoint::load::test::values;
    use crate::checkpoint::{Checkpoint, load_at};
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

    type Loaded<const C: Config> = SplitHalf<Head, Source<bf16, Chip, Table<C>>>;

    /// A query's rotation is its key's times `1 + 0.1 * ln(1 + floor(position / 16384))`.
    #[test]
    fn tempers_the_rotation_of_queries_alone() {
        let table: Loaded<{ mistral3::CONFIG }> = load_at(checkpoint().view(), "").unwrap();
        let table = values(&table.frequency);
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
        let table = load_at::<Loaded<QWEN3_8B>>(checkpoint().view(), "");
        assert!(matches!(table, Err(Error::Unsupported { .. })));
    }
}
