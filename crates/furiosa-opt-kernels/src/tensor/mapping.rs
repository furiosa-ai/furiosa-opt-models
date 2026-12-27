//! Row grouping and explicit copies between device tensor mappings.

use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::axis::Lanes;
use super::live::BlockPrefix;
use super::map::ConstMapping;
use crate::Module;

pub(crate) type BroadcastClusters = m![1 # 2];
pub(crate) type BroadcastSlices = m![1 # 256];

/// Flattened logical element count, independent of the input's named axes.
#[derive(Clone, Debug)]
pub(crate) struct Flat<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Flat<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = S::SIZE;
}

/// Packet-padded rows retain the logical lane count for short batches.
pub type Packets<R> = m![R / ({ Symbol<Lanes<R>> }), R % ({ Symbol<Lanes<R>> }) # 8];

/// Row groups and lane coordinates for projections sharing eight-lane vector packets.
pub struct Rows<R>(PhantomData<R>);

/// One cluster for one lane group, both clusters when the rows span several groups.
#[derive(Clone, Debug)]
pub struct Clusters<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Clusters<R> {
    const NAME: Ident = Ident::new("Clusters");
    const SIZE: usize = if Lanes::<R>::SIZE < R::SIZE { 2 } else { 1 };
}

impl<R: AxisName> Rows<R> {
    pub type Groups = m![R / ({ Symbol<Lanes<R>> })];
    pub type Lanes = m![R % ({ Symbol<Lanes<R>> })];
    pub type Spatial = m![R / ({ Symbol<Lanes<R>> }) % ({ Symbol<Clusters<R>> })];
    pub type Serial = m![R / ({ Symbol<Lanes<R>> }) / ({ Symbol<Clusters<R>> })];
    pub type Selected = m![{ Self::Groups } = 1 # ({ Self::Groups })];
    pub type SelectedMut = m![{ Self::Groups } = 1 #{!} ({ Self::Groups })];
    pub type Elements<Inner: M> = m![{ Self::Selected }, { Self::Lanes }, { Inner }];
    pub type GroupMut<Inner: M> = m![{ Self::SelectedMut }, { Self::Lanes }, { Inner }];

    pub fn group<'a, D: Scalar, Chips: M, S: M, I: M>(
        rows: DmTensorView<'a, D, m![1], Chips, S, m![R, { I }]>,
        at: usize,
    ) -> DmTensorView<'a, D, m![1], Chips, S, Self::Elements<I>> {
        rows.tile::<Self::Groups, 1, Self::Elements<I>>(at)
    }
}

/// Names the copies of a broadcast: a slice then stands for any index of an axis its values do not
/// depend on. Moves nothing.
pub fn name_copies<D: Scalar, X: M, C, S, E, C2, S2>(
    copies: DmTensor<D, X, C, S, E>,
) -> DmTensor<D, X, C2, S2, E>
where
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    C2: ConstMapping,
    S2: ConstMapping,
{
    const {
        assert!(
            C::MAP.names_copies(C2::MAP, S::MAP.concat(E::MAP))
                && S::MAP.names_copies(S2::MAP, C::MAP.concat(E::MAP)),
            "only the copies of a broadcast take a new name"
        );
    }
    // SAFETY: the assertion leaves every named digit in place and names only equal copies.
    unsafe { copies.reshape() }
}

/// Generic DM copy into the mapping selected by the consumer; unlike embedding Reorder,
/// the destination cluster, slice and element mappings are all caller-selected.
pub struct Reorder<C, S, E>(PhantomData<(C, S, E)>);

impl<C, S, E> Default for Reorder<C, S, E> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Scalar, Chip: M, InputCluster: M, InputSlices: M, InputElements: M, Chips: M, S: M, E: M>
    Module<DmTensor<D, Chip, InputCluster, InputSlices, InputElements>> for Reorder<Chips, S, E>
{
    type Output = DmTensor<D, Chip, Chips, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensor<D, Chip, InputCluster, InputSlices, InputElements>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        input.view().to_dm_view(&mut device.tdma, output.view_mut());
        output
    }
}

/// Reinterpret contiguous axes as Output: by value shares storage, by reference copies HBM.
#[derive(DeviceSend)]
pub struct Reshape<Output>(pub PhantomData<Output>);

impl<Output> Reshape<Output> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Output> Clone for Reshape<Output> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Output> Copy for Reshape<Output> {}

impl<Output> fmt::Debug for Reshape<Output> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Reshape")
    }
}

impl<Output> Default for Reshape<Output> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D, SX, SC, SS, SE, DX, DC, DS, DE> Module<DmTensor<D, SX, SC, SS, SE>>
    for Reshape<DmTensor<D, DX, DC, DS, DE>>
where
    D: Scalar,
    SX: M,
    SC: M,
    SS: M,
    SE: M,
    DX: M,
    DC: M,
    DS: M,
    DE: M,
{
    type Output = DmTensor<D, DX, DC, DS, DE>;

    fn forward(&self, _: &mut Device, input: DmTensor<D, SX, SC, SS, SE>) -> Self::Output {
        const {
            assert!(
                SX::SIZE == DX::SIZE
                    && SC::SIZE == DC::SIZE
                    && SS::SIZE == DS::SIZE
                    && SE::SIZE == DE::SIZE,
                "DM Reshape must preserve chip, cluster, slice, and element counts"
            );
        }
        // SAFETY: chip, cluster, slice, and element sizes match; storage layout is unchanged.
        unsafe { input.reshape() }
    }
}

impl<D: Scalar, Chips: M, Input: M, Output: M> Module<HbmTensor<D, Chips, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chips, Output>;

    fn forward(&self, _: &mut Device, input: HbmTensor<D, Chips, Input>) -> Self::Output {
        // SAFETY: only contiguous element coordinates change; reshape checks the size.
        unsafe { input.reshape() }
    }
}

impl<D: Scalar, Chips: M, R: AxisName, T: AxisName, O: AxisName, Heads: AxisName, Head: AxisName>
    Module<BlockPrefix<HbmTensor<D, Chips, m![R, O]>, R, T>> for Reshape<m![Heads, Head]>
{
    type Output = BlockPrefix<HbmTensor<D, Chips, m![R, Heads, Head]>, R, T>;

    fn forward(
        &self,
        _: &mut Device,
        input: BlockPrefix<HbmTensor<D, Chips, m![R, O]>, R, T>,
    ) -> Self::Output {
        const { assert!(O::SIZE == Heads::SIZE * Head::SIZE) };
        let work = input.with(());
        // SAFETY: O == Heads * Head splits each row's contiguous channels into heads.
        work.with(unsafe { input.into_value().reshape() })
    }
}

impl<D: MaterializableScalar, Chip: M, Input: M, Output: M> Module<&HbmTensor<D, Chip, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chip, Output>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chip, Input>) -> Self::Output {
        let mut output = HbmTensor::new();
        // SAFETY: contiguous coordinates change without changing size or chip placement.
        unsafe { input.view().reshape::<Chip, Output>() }
            .to_hbm_view(&mut device.tdma, output.view_mut());
        output
    }
}

/// Copy the same elements into `Output`'s storage, which pads them differently.
#[derive(DeviceSend)]
pub struct Relayout<Output>(PhantomData<Output>);

impl<Output> Default for Relayout<Output> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: MaterializableScalar, Chip: M, Input: M, Output: M> Module<&HbmTensor<D, Chip, Input>>
    for Relayout<Output>
{
    type Output = HbmTensor<D, Chip, Output>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chip, Input>) -> Self::Output {
        input.to_hbm(&mut device.tdma)
    }
}

/// Elements in a 256-bit DMA packet.
#[derive(Clone, Debug)]
pub(crate) struct Packet<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Packet<D> {
    const NAME: Ident = Ident::new("Packet");
    const SIZE: usize = 256 / D::BITS;
}

/// Split each row's consecutive feature columns into two owned tensors.
#[derive(DeviceSend)]
pub struct Split<Left, Right>(pub PhantomData<(Left, Right)>);

impl<
    D: Scalar,
    Rows: AxisName,
    Width: AxisName,
    Left: AxisName,
    Right: AxisName,
    Chips: M + 'static,
> Module<&HbmTensor<D, Chips, m![Rows, Width]>> for Split<Left, Right>
{
    type Output = (
        HbmTensor<D, Chips, m![Rows, Left]>,
        HbmTensor<D, Chips, m![Rows, Right]>,
    );

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, m![Rows, Width]>) -> Self::Output {
        const { assert!(Width::SIZE == Left::SIZE + Right::SIZE) };
        todo!("NPU split of each row into its first L and remaining R feature columns")
    }
}
