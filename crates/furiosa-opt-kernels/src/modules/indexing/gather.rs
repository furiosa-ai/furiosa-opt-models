//! Rows read by index.

use crate::Module;
use crate::functional::attention::table;
use crate::functional::attention::table::{Access, Offsets};
use crate::functional::embedding::gather;
use crate::functional::embedding::gather::{Prefix, Read, RowStorage};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Rows selected by index: rows of a row list, a dense tensor or key and value storage at aligned
/// byte offsets, one lane group of at most eight rows a transfer, and the rows of a paged history.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Gather;

impl<W: AxisName, R: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(&RowStorage<W, D, Chips>, &HbmTensor<i32, Chips, m![R]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (&RowStorage<W, D, Chips>, &HbmTensor<i32, Chips, m![R]>),
    ) -> Self::Output {
        gather::embedding_list(device, input, offsets)
    }
}

impl<W: AxisName, R: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&(RowStorage<W, D, Chips>, HbmTensor<i32, Chips, m![R]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): &(RowStorage<W, D, Chips>, HbmTensor<i32, Chips, m![R]>),
    ) -> Self::Output {
        self.forward(device, (input, offsets))
    }
}

impl<W: AxisName, R: M, D: MaterializableScalar, C: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![{ R }, W]>,
        &HbmTensor<i32, Chips, m![C]>,
    )> for Gather
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (
            &HbmTensor<D, Chips, m![{ R }, W]>,
            &HbmTensor<i32, Chips, m![C]>,
        ),
    ) -> Self::Output {
        gather::embedding(device, input, offsets)
    }
}

impl<W: AxisName, N: AxisName, C: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&(HbmTensor<D, Chips, m![N, W]>, HbmTensor<i32, Chips, m![C]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, offsets): &(HbmTensor<D, Chips, m![N, W]>, HbmTensor<i32, Chips, m![C]>),
    ) -> Self::Output {
        self.forward(device, (rows, offsets))
    }
}

/// Key and value rows from caller-owned storage at independent byte offsets.
impl<Width: AxisName, Count: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &table::KeyValue<RowStorage<Width, D, Chips>>,
        &Offsets<Count, Chips>,
    )> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Count, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        (cache, offsets): (
            &table::KeyValue<RowStorage<Width, D, Chips>>,
            &Offsets<Count, Chips>,
        ),
    ) -> Self::Output {
        (
            self.forward(&mut *device, (&cache.0, &offsets.0)),
            self.forward(device, (&cache.1, &offsets.1)),
        )
    }
}

impl<Width: AxisName, Count: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&Access<Width, Count, D, Chips>> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Count, Width]>>;

    fn forward(&self, device: &mut Device, cache: &Access<Width, Count, D, Chips>) -> Self::Output {
        self.forward(device, (&cache.0, &cache.1.0))
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(&RowStorage<W, D, Chips>, &Offsets<Q, Chips>)> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Q, W]>>;

    fn forward(
        &self,
        device: &mut Device,
        (storage, offsets): (&RowStorage<W, D, Chips>, &Offsets<Q, Chips>),
    ) -> Self::Output {
        (
            self.forward(&mut *device, (storage, &offsets.0)),
            self.forward(device, (storage, &offsets.1)),
        )
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Chips: M + 'static,
    D: MaterializableScalar,
> Module<Read<'_, Heads, Head, C, S, E, I, Chips, D>> for Gather
{
    type Output = DmTensor<D, Chips, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: Read<'_, Heads, Head, C, S, E, I, Chips, D>,
    ) -> Self::Output {
        gather::embedding_heads(device, input)
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Sparse: M,
    L: M,
    Chips: M + 'static,
    D: MaterializableScalar,
> Module<Prefix<Read<'_, Heads, Head, C, S, E, I, Chips, D>, Sparse, &HbmTensor<i32, Chips, L>>>
    for Gather
{
    type Output = DmTensor<D, Chips, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips, D>,
            Sparse,
            &HbmTensor<i32, Chips, L>,
        >,
    ) -> Self::Output {
        gather::embedding_prefix(device, input)
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Sparse: M,
    IdxC: M,
    IdxPe: M,
    L: M,
    Chips: M + 'static,
    D: MaterializableScalar,
>
    Module<
        Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips, D>,
            Sparse,
            &SpmTensor<i32, Chips, IdxC, IdxPe, L>,
        >,
    > for Gather
{
    type Output = DmTensor<D, Chips, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips, D>,
            Sparse,
            &SpmTensor<i32, Chips, IdxC, IdxPe, L>,
        >,
    ) -> Self::Output {
        gather::embedding_scratch(device, input)
    }
}
