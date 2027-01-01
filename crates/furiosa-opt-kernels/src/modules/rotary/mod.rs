//! Rotary position embeddings: the layers that rotate query and key heads by their positions.

use crate::Module;
use crate::functional::elementwise::complex::Coefficients;
pub use crate::functional::elementwise::complex::{InputHalf, OutputHalf, Row};
use crate::functional::elementwise::mul;
use crate::tensor::{Chip, layout::Single, live::Live, memory::Transfer, prelude::*};
use core::marker::PhantomData;

mod resident;
mod rows;

/// The coefficients of every position.
pub(crate) type Table<Position, Half> =
    HbmTensor<bf16, Chip, m![Position, Half, OutputHalf, InputHalf]>;

/// Each of `Rows` rows' rotation over the rotated dimensions: `[cos | sin]` for the first input
/// half and `[-sin | cos]` for the second.
pub type Rotation<Rotated, Chips = Chip, Rows = Single> = (
    Coefficients<Rows, Rotated, Chips>,
    Coefficients<Rows, Rotated, Chips>,
);

/// Cosine and sine for adjacent feature pairs, in token order.
type Phases<Rows, Head> = (
    HbmTensor<f32, m![1], m![Rows, Head / 2]>,
    HbmTensor<f32, m![1], m![Rows, Head / 2]>,
);

type Dense<Width, Rows> = HbmTensor<f32, m![1], m![Rows, Width]>;
type Qkv<Width, Rows> = (Dense<Width, Rows>, Dense<Width, Rows>, Dense<Width, Rows>);

/// Rotate the first Rotated/2 pairs across the two Head/2 halves by each row's rotation; `D` is
/// the element type of the rotated key output and `Table` holds any precomputed frequency table.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Rotary<
    Head: AxisName,
    Rotated: AxisName = Head,
    D: Scalar = bf16,
    Chips: M = Chip,
    Table = (),
> {
    pub table: Table,
    pub head: PhantomData<(Head, Rotated, D, Chips)>,
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Rotary<Head, Rotated, D, Chips, ()> {
    pub const fn new() -> Self {
        Self::with(())
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M, Table>
    Rotary<Head, Rotated, D, Chips, Table>
{
    pub const fn with(table: Table) -> Self {
        Self {
            table,
            head: PhantomData,
        }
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
        mul(device, (input, [&rotation.0, &rotation.1], output))
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Default
    for Rotary<Head, Rotated, D, Chips, ()>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Scalar, Head: AxisName, Q: AxisName, K: AxisName, R: AxisName>
    Module<(
        (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>),
        &HbmTensor<i32, m![1], m![R]>,
    )> for Rotary<Head, Head, bf16, Chip, HbmTensor<f32, m![1], m![Head / 2]>>
{
    type Output = (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>);

    fn forward(
        &self,
        _: &mut Device,
        _: (Self::Output, &HbmTensor<i32, m![1], m![R]>),
    ) -> Self::Output {
        const {
            assert!(
                Head::SIZE > 0
                    && Head::SIZE % 2 == 0
                    && Q::SIZE % Head::SIZE == 0
                    && K::SIZE % Head::SIZE == 0
            );
        }
        todo!(
            "NPU half-split per-head rotary: angle=position*frequency, FP32 sine/cosine and products, source-dtype output"
        )
    }
}

impl<Head: AxisName, W: AxisName, R: AxisName> Module<(Qkv<W, R>, &Phases<R, Head>)>
    for Rotary<Head>
{
    type Output = Qkv<W, R>;

    fn forward(&self, _: &mut Device, _: (Qkv<W, R>, &Phases<R, Head>)) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE % 2 == 0 && W::SIZE % Head::SIZE == 0) };
        todo!(
            "NPU adjacent-pair query/key rotation using caller-supplied cosine and sine per token"
        )
    }
}

impl<Head: AxisName, Q: AxisName, K: AxisName>
    Module<(
        &HbmTensor<bf16, m![1], m![Q, Head]>,
        &HbmTensor<bf16, m![1], m![K, Head]>,
        &Phases<Single, Head>,
    )> for Rotary<Head>
{
    type Output = (
        HbmTensor<bf16, m![1], m![Q, Head]>,
        HbmTensor<bf16, m![1], m![K, Head]>,
    );

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<bf16, m![1], m![Q, Head]>,
            &HbmTensor<bf16, m![1], m![K, Head]>,
            &Phases<Single, Head>,
        ),
    ) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE.is_multiple_of(2)) };
        todo!("NPU adjacent-pair rotary transform, sharing one position across query and key heads")
    }
}

impl<Head: AxisName, R: AxisName> Module<&HbmTensor<i32, m![1], m![R]>>
    for Rotary<
        Head,
        Head,
        bf16,
        Chip,
        (
            HbmTensor<f32, m![1], m![Head / 2]>,
            HbmTensor<f32, m![1], m![1]>,
        ),
    >
{
    type Output = Phases<R, Head>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, m![1], m![R]>) -> Self::Output {
        todo!("NPU amplitude * (cos, sin)(position * inverse frequency) for every position")
    }
}
