//! Rolled 43-layer + Tail 4-chip checkpoint-exact DeepSeek-V4 step (`2×SWA + 1×C4h + 20×C128 + 20×C4 + VocabShard`).

pub mod attn;
pub mod comp;
pub mod embed;
pub mod moe;
pub mod step;
pub mod tail;
mod tail_hc;
mod tail_head;
mod tail_norm;
mod tail_reduce;
mod tail_score;
pub mod types;

pub use step::dsv4_exact_43l;
pub use tail::{
    Exact43TailWeights, HeadMask, HeadRevId, HeadScale, HeadWeightFp8, VocabTile, VocabTiles,
};
pub use types::{
    C4Experts, C4FullBlocks, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4Inter, C4LocalRows,
    C4MaxGroups, C4MaxRows, C4OGroups, C4OLora, C4QLora, C4SlotRows, C4Slots, C4SlotsPerRow,
    C4Streams, Exact43Input, Exact43State, Exact43Weights, HashExperts, HashMaxGroups, HashVocab,
    KvPoolSlots, L1, L3, L20, L21, L40, L43, StrictLive,
};
