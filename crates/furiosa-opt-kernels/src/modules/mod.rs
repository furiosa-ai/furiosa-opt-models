#![deny(clippy::all)]
//! Reusable model structures composed from ops: attention, feed-forward, layers and heads.

#![deny(clippy::arbitrary_source_item_ordering)]

pub mod attention;
pub mod audio;
pub mod contrastive;
pub mod convolution;
pub mod diffusion;
pub mod feedforward;
pub mod gaussian;
/// The identity a tiled feed-forward fixture passes its query, key and value projections through.
#[cfg(test)]
#[allow(non_snake_case)]
pub(crate) mod generic {
    pub(crate) fn Named<M>(module: M) -> M {
        module
    }
}
pub mod language;
pub mod lora;
pub mod multimodal;
pub mod parallel;
pub mod recurrent;
pub mod residual;
pub mod transformer;
pub mod vision;
