//! Atomic routing primitives: choice selection (`Winner`, `Exclude`), counting (`Histogram`,
//! `Rank`), slice-local compaction (`Filter`), and block-offset planning (`BlockCount`, `Slots`,
//! `Owners`).

pub mod count;
pub mod filter;
pub mod offset;
pub mod topk;

pub use count::{Histogram, MaskActive, Rank};
pub use filter::{Filter, FilterScalar};
pub use offset::{BlockCount, Owners, Slots};
pub use topk::{Exclude, Winner};
