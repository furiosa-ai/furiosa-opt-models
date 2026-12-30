//! The argmax of a vocabulary, and the largest weight of each output bin.

use crate::Module;
use crate::functional::linear::argmax;
use crate::functional::linear::argmax::{Candidates, Selected};
use crate::functional::linear::stream::{Columns, land_columns};
use crate::primitives::hardware::layout::Single;
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Max-reduce nonnegative weights into zero-initialized output bins.
/// An index of -1 excludes that row; other indices must be in 0..Bins::SIZE.
#[derive(DeviceSend)]
pub struct ScatterMax<Bins>(pub PhantomData<Bins>);

impl<Bins> Clone for ScatterMax<Bins> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Bins> Copy for ScatterMax<Bins> {}

impl<Bins: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<f32, Chips, m![Rows, Single]>,
        &HbmTensor<i32, Chips, m![Rows]>,
    )> for ScatterMax<Bins>
{
    type Output = HbmTensor<f32, Chips, m![Single, Bins]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, indices): (
            &HbmTensor<f32, Chips, m![Rows, Single]>,
            &HbmTensor<i32, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        argmax::scatter_max(device, weights, indices)
    }
}

impl<Bins: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&(
        HbmTensor<f32, Chips, m![Rows, Single]>,
        HbmTensor<i32, Chips, m![Rows]>,
    )> for ScatterMax<Bins>
{
    type Output = HbmTensor<f32, Chips, m![Single, Bins]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, indices): &(
            HbmTensor<f32, Chips, m![Rows, Single]>,
            HbmTensor<i32, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        self.forward(device, (weights, indices))
    }
}

/// First maximum of a finite vocabulary vector, or of each row's candidates over a projection's
/// passes; ties choose the lowest index. The index tensor is bound once.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Argmax<V: AxisName, Chips: M = Chip, Indices = HbmTensor<i32, Chips, m![V]>> {
    /// Reversed token IDs V::SIZE - 1 - token; larger ranks choose the first tied index.
    pub indices: Indices,
    pub vocabulary: PhantomData<fn() -> (V, Chips)>,
}

impl<V: AxisName, Chips: M, Indices> Argmax<V, Chips, Indices> {
    pub const fn new(indices: Indices) -> Self {
        Self {
            indices,
            vocabulary: PhantomData,
        }
    }
}

impl<V: AxisName, Chips: M + 'static, Indices: Borrow<HbmTensor<i32, Chips, m![V]>>>
    Argmax<V, Chips, Indices>
{
    /// This argmax with its ranks in data memory, as columns a projection's passes read.
    pub(crate) fn to_dm<Hidden: AxisName>(
        &self,
        device: &mut Device,
    ) -> Argmax<V, Chips, Columns<Hidden, V, i32, Chips>> {
        Argmax::new(land_columns(device, self.indices.borrow()))
    }
}

impl<V: AxisName, Chip: M> Module<&HbmTensor<bf16, Chip, m![V]>> for Argmax<V, Chip> {
    type Output = HbmTensor<i32, Chip, m![1 # 4]>;

    fn forward(&self, device: &mut Device, logits: &HbmTensor<bf16, Chip, m![V]>) -> Self::Output {
        argmax::first(device, logits, &self.indices)
    }
}

impl<V: AxisName, Hidden: AxisName, Chips: M + 'static>
    Argmax<V, Chips, Columns<Hidden, V, i32, Chips>>
{
    /// Empty candidates of `Rows` rows, for a projection's passes to push.
    pub fn candidates<Rows: AxisName>(&self) -> Candidates<'_, Hidden, V, Rows, Chips> {
        Candidates::new(&self.indices)
    }
}

impl<Hidden: AxisName, V: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<Candidates<'_, Hidden, V, Rows, Chips>>
    for Argmax<V, Chips, Columns<Hidden, V, i32, Chips>>
{
    type Output = Selected<Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        candidates: Candidates<'_, Hidden, V, Rows, Chips>,
    ) -> Self::Output {
        argmax::first_candidates(device, candidates)
    }
}
