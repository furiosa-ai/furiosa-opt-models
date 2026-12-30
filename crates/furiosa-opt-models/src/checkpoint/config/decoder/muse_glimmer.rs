//! What the config of a Muse Glimmer checkpoint must declare.

use super::{Compiled, Fields, KEYS, Rope};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::common::{language::language, projections::Projections};
use crate::checkpoint::config::{fixed, parse};
use furiosa_opt_kernels::kernels::attention::geometry::QueryWidth;
use furiosa_opt_kernels::models::decoder::muse_glimmer::{
    EPSILON, FULL, FullWindows, Head, Hidden, Intermediate, KvHeads, PERIOD, Queries, SLIDING,
    THETA, Vocabulary, WINDOW,
};
use furiosa_opt_kernels::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use serde_json::Value;

/// The modules the checkpoint leaves in BF16.
const EXCLUDED: [&str; 3] = ["re:.*vision.*", "lm_head", "re:.*embed_tokens.*"];

#[derive(Deserialize)]
struct Own {
    layer_rope_theta: Vec<f64>,
    rope_parameters: Rope,
}

pub(crate) fn check(source: View<'_>) -> Result<(), Error> {
    const {
        assert!(QueryWidth::<4096>::SIZE == Queries::SIZE * Head::SIZE);
    }
    let fields = |text: &Value| {
        parse::<Fields>(text)?.check(&Compiled {
            sizes: [
                Hidden::SIZE,
                Intermediate::SIZE,
                Queries::SIZE,
                KvHeads::SIZE,
                Head::SIZE,
                Vocabulary::SIZE,
            ],
            layers: SLIDING + FULL,
            period: PERIOD,
            window: WINDOW,
            positions: FullWindows::SIZE * KEYS,
            epsilon: f32::from_bits(EPSILON as u32),
            activation: "silu",
            tied: false,
        })?;
        let own: Own = parse(text)?;
        let bases: Vec<_> = (1..=SLIDING + FULL)
            .map(|layer| match layer.is_multiple_of(PERIOD) {
                true => 0.0,
                false => f64::from(THETA),
            })
            .collect();
        fixed("layer_rope_theta", own.layer_rope_theta, bases)?;
        let compiled = Rope::new("default", THETA, None);
        fixed("rope_parameters", own.rope_parameters, compiled)
    };
    language(source.config())
        .and_then(|text| fields(&text))
        .map_err(|refusal| refusal.at(source.config_name()))?;
    Projections::Stored(Quantization::FP8_BLOCK).admits(source, &EXCLUDED)
}
