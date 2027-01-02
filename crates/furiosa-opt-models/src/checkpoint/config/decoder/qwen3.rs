//! What the config of a Qwen3 checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::common::projections::Projections;
use furiosa_opt_kernels::models::decoder;
use furiosa_opt_kernels::models::decoder::qwen3::{EPSILON, QWEN3_8B};

/// Refuses `source` unless it is of the size `C` and stores `projections`, the head's among them
/// when they are quantized.
pub(crate) fn check<const C: decoder::Config>(
    source: &Checkpoint,
    projections: Projections,
) -> Result<(), Error> {
    let config = Config {
        epsilon: EPSILON,
        // Every published size but the largest shares its embedding with its head.
        tied: C.hidden < QWEN3_8B.hidden,
        window: Window::Disabled,
        rotary: Spectrum::Configured,
    };
    config.check::<C>(source, projections, &[])
}

/// Refuses `source` unless it holds a base model of dimensions `C` under `scope` and none elsewhere.
pub(crate) fn base<const C: decoder::Config>(
    source: &Checkpoint,
    scope: &str,
) -> Result<(), Error> {
    check::<C>(source, Projections::Dense)?;
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    let (root, nested) = ("embed_tokens.weight", "model.embed_tokens.weight");
    match (
        source.tensors.contains_key(root),
        source.tensors.contains_key(nested),
        scope,
    ) {
        (true, true, _) => Err(invalid(
            root,
            format!("the checkpoint holds a base model at its root and under {PREFIX}"),
        )),
        (false, true, "") => Err(invalid(
            nested,
            format!("the checkpoint holds the base model under {PREFIX}"),
        )),
        (_, false, PREFIX) => Err(invalid(
            nested,
            format!("the checkpoint holds no base model under {PREFIX}"),
        )),
        _ => Ok(()),
    }
}
