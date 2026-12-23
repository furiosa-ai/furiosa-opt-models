//! Rows selected, stored or copied by index.

pub use copy::copy;

pub mod address;
mod copy;
pub mod gather;
pub mod packed;
pub mod panels;
pub mod scatter;
pub mod sequence;
pub mod table;
