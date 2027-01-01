//! Rotary position embeddings: the layers that rotate query and key heads by their positions.

use crate::functional::elementwise::complex::Coefficients;
pub use crate::functional::elementwise::complex::{InputHalf, OutputHalf, Row};
use crate::functional::elementwise::mul;
use crate::tensor::{Chip, layout::Single, live::Live, memory::Transfer, prelude::*};
use core::fmt;
use core::marker::PhantomData;
pub use phases::{Adjacent, Frequencies};
pub use table::SplitHalf;
pub(crate) use table::Table;

mod phases;
mod resident;
mod rows;
mod table;

/// Each of `Rows` rows' rotation over the rotated dimensions: `[cos | sin]` for the first input
/// half and `[-sin | cos]` for the second.
#[derive(DeviceSend)]
pub struct Rotation<Rotated: AxisName, Chips: M = Chip, Rows: AxisName = Single> {
    pub low: Coefficients<Rows, Rotated, Chips>,
    pub high: Coefficients<Rows, Rotated, Chips>,
}

impl<Rotated: AxisName, Chips: M, Rows: AxisName> Rotation<Rotated, Chips, Rows> {
    /// The coefficients of each input half.
    #[inline(always)]
    pub(crate) fn halves(&self) -> [&Coefficients<Rows, Rotated, Chips>; 2] {
        [&self.low, &self.high]
    }
}

impl<Rotated: AxisName, Chips: M, Rows: AxisName> fmt::Debug for Rotation<Rotated, Chips, Rows> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rotation")
            .field("low", &self.low)
            .field("high", &self.high)
            .finish()
    }
}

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
    pub fn write<Width: AxisName, R: AxisName>(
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
        mul(device, (input, rotation.halves(), output))
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Default
    for Rotary<Head, Rotated, D, Chips>
{
    fn default() -> Self {
        Self::new()
    }
}
