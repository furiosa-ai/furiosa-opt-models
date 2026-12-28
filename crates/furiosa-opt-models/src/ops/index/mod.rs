//! Rows selected, stored or copied by index.

pub use copy::copy;
pub use sum_codebooks::SumCodebooks;

mod copy;
pub mod frame_rows_pe4;
pub mod gather;
pub mod gather_pe4;
pub mod packed;
pub mod panels;
pub mod scatter;
pub mod sequence;
pub mod sum_codebooks;
pub mod table;
