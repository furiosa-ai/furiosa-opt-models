//! Transformer layers distinguished by norm placement around attention and feed-forward branches.

pub use cross::CrossLayer;
pub use layer::{PreNorm, SandwichNorm};
pub use tapped::TappedStack;

mod cross;
mod layer;
mod tapped;
