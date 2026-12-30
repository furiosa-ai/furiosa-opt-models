//! Rotary position embeddings: the layers that rotate query and key heads by their positions.

pub use crate::functional::elementwise::multiply::Temperature;
use crate::functional::rotary::ahead;
pub use crate::functional::rotary::group::{InputHalf, OutputHalf};
pub use crate::functional::rotary::{PairFrequencies, Rotation, Row};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub use phases::{Adjacent, Axial, Frequencies};
pub use table::SplitHalf;

mod normalized;
mod phases;
mod resident;
mod rows;
mod table;

/// Rotate the first Rotated/2 pairs across the two Head/2 halves by each row's rotation; `D` is
/// the element type of the rotated key output.
#[derive(DeviceSend, Transfer)]
pub struct Rotary<Head: AxisName, Rotated: AxisName = Head, D: Scalar = bf16, Chips: M = Chip>(
    pub PhantomData<(Head, Rotated, D, Chips)>,
);

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Rotary<Head, Rotated, D, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Dimension permutation that places each rotated pair across the two head halves.
    pub const fn paired(dim: usize) -> usize {
        let (head, rotated) = (Head::SIZE, Rotated::SIZE);
        let (half, pair, rest) = (head / 2, rotated / 2, (head - rotated) / 2);
        if dim < pair {
            dim
        } else if dim < rotated {
            dim - pair + half
        } else if dim < rotated + rest {
            dim - rotated + pair
        } else {
            dim - rotated - rest + half + pair
        }
    }
}

impl<Head: AxisName, Chips: M> Rotary<Head, Head, bf16, Chips> {
    /// Write rotated Q/K into caller-owned HBM storage. Only tiles intersecting the live
    /// interval are written; all other rows retain their bytes. The edge-padding contract
    /// is the same as the HBM Live `Module` implementation. Input tiles and their coefficient
    /// tables prefetch together.
    pub fn write_live<Width: AxisName, R: AxisName>(
        &self,
        device: &mut Device,
        (input, rotation): (
            Live<
                (
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                ),
                R,
            >,
            &Rotation<Head, Chips, R>,
        ),
        output: (
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
        ),
    ) -> Live<(), R> {
        ahead::rotate_live(device, (input, rotation), output)
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Default
    for Rotary<Head, Rotated, D, Chips>
{
    fn default() -> Self {
        Self::new()
    }
}
