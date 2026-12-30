//! Elementwise sums, in FP32 and rounded once.

use furiosa_opt_std::prelude::*;

use super::{Flat, Registers, Rows, Window};
use crate::Module;
use crate::functional::normalization::adaptive::gated;
use crate::functional::normalization::span::Owned;
use crate::functional::normalization::{
    Cluster, Element, FeatureSlices, Offset, Operand, Spread, Tile, TileRows, span,
};
use crate::primitives::hardware::layout::Single;
use crate::primitives::hardware::ve::{Own, Packets, Target};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Prefix, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;

type Elements<E> = m![{ Symbol<Flat<E>> }];

/// Elementwise sum of two tensors in the same layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Add;

impl Add {
    /// `left + right` in FP32, rounded once to BF16, the terms read interleaved along `Inputs` in
    /// `Time` packets of `Run` runs of `Packet` values, stored into `sink`.
    pub(crate) fn of<
        'l,
        Time: M,
        Run: M,
        Packet: M,
        Inputs: AxisName,
        Chip: M,
        Cluster: M,
        Slice: M,
        Element: M,
        Out,
    >(
        device: &mut Device,
        (left, right): (
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
        ),
        sink: Out,
    ) -> Out::Output
    where
        Out: Target<Element>
            + CommitTarget<bf16, Chip, Cluster, Slice, <Out as Target<Element>>::Element>,
    {
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, Chip, Cluster, Slice, Element>, Interleave<Time, Run>>::eights(
                |pair, ()| pair.zip_add(),
            ),
            (left.view(), right.view(), (), sink),
        )
    }
}

/// FP32 partial sums in any common DM layout, streamed together without a VRF-sized
/// operand or a BF16 rounding. Flattening changes only local axis names.
impl<'a, 'b, Chips: M, Cluster: M, Slice: M, E: M + 'static>
    Module<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
    )> for Add
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
        ),
    ) -> Self::Output {
        add::<{ Tu::Main }, _, _, _, _, _>(device, left, right)
    }
}

/// One ordinary pointwise window from each operand, preserving the HBM mapper's rounding.
impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add
{
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right = contramap::<Registers<S, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            right.view(),
        );
        let sum = zip_with(
            &mut *device,
            ZipWith::<Rows<f32, S, Chips>>::on(|x, y| x.add(y)),
            (left.view(), &right),
        );
        sum.round_to(&mut device.main)
    }
}

// --8<-- [start:add]
/// HBM inputs and output retain their element type and physical layout.
impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Add
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Window::<S>::combine::<_, false, Chips>(device, left, right)
    }
}

/// DM rows accumulate in f32 and round the result to bf16.
impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Spread<Hidden, Rows, Chips>,
        &'y Spread<Hidden, Rows, Chips>,
    )> for Add
{
    type Output = Spread<Hidden, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Spread<Hidden, Rows, Chips>,
            &'y Spread<Hidden, Rows, Chips>,
        ),
    ) -> Self::Output {
        type Operand<Hidden, Rows, Chips> =
            VrfTensor<f32, Chips, Cluster, FeatureSlices<Hidden>, Element<Hidden, Rows>>;
        let rhs = contramap::<Operand<Hidden, Rows, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            rhs.view(),
        );
        map(
            device,
            Map::<Self::Output, Own<Element<Hidden, Rows>>>::on(|x| x.plus(&rhs)),
            lhs.view(),
        )
    }
}

/// Both terms are the same rows of one launch, all of them or one span; the sum keeps their live
/// rows.
impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
        &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
    )> for Add
{
    type Output = Live<Spread<Hidden, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
            &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
        ),
    ) -> Self::Output {
        lhs.with(self.forward(device, (lhs.value(), rhs.value())))
    }
}

/// The live rows of each cluster's half, capped at the half; the sum keeps the terms' live rows.
impl<Width: AxisName, Rows: AxisName, R: AxisName, Chips: M + 'static>
    Module<(
        &Live<Owned<Width, Rows, Chips>, R>,
        &Live<Owned<Width, Rows, Chips>, R>,
    )> for Add
{
    type Output = Live<Owned<Width, Rows, Chips>, R>;

    fn forward(
        &self,
        context: &mut Device,
        (lhs, rhs): (
            &Live<Owned<Width, Rows, Chips>, R>,
            &Live<Owned<Width, Rows, Chips>, R>,
        ),
    ) -> Self::Output {
        let reach = span::reach::<Rows>(lhs.rows());
        let mut sum = Owned::<Width, Rows, Chips>::new();
        type Groups<Rows> = m![Rows % (Rows / 2) / 8];
        zip_with(
            context,
            ZipWith::<
                Owned<Width, Rows, Chips>,
                Interleave<Groups<Rows>, m![Rows % 8, { Offset<Width> } / 8]>,
            >::eights(|pair, ()| pair.zip_add()),
            (
                lhs.value().view(),
                rhs.value().view(),
                (),
                sum.view_mut(),
                Prefix::<Groups<Rows>>::new(reach.div_ceil(8)),
            ),
        );
        lhs.with(sum)
    }
}

// --8<-- [end:add]

/// The FP32 vectors of the features the add keeps in its registers: the gate and the residual.
const VECTORS: usize = 2;

/// `x + gate * branch` per row of an FP32 residual and a BF16 branch, FP32 inside and out, a tile
/// at a time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<W: AxisName, R: AxisName, Chips: M>
    Module<(
        &HbmTensor<f32, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<f32, Chips, m![Single, W]>,
    )> for gated::Add
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &HbmTensor<f32, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<f32, Chips, m![Single, W]>,
        ),
    ) -> Self::Output {
        type T<W> = Symbol<TileRows<W, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<W, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<W, VECTORS>::SIZE
        };
        let in_dm = contramap::<Tile<f32, R, W, VECTORS, Chips>, { Transport::Tdma }, (), _>(
            device,
            gate.view().relabel::<Chips, m![W]>(),
        );
        type Held<R, W, Chips> = Operand<f32, R, W, VECTORS, Chips>;
        let gate = contramap::<Held<R, W, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            in_dm.view(),
        );
        let input_tile = |at| {
            input
                .view()
                .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at)
        };
        let input_to_dm = |device: &mut Device,
                           at: usize,
                           tile: &mut Tile<f32, R, W, VECTORS, Chips>| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (input_tile(at), tile.view_mut()));
        };
        let branch_to_dm =
            |device: &mut Device, at: usize, tile: &mut Tile<bf16, R, W, VECTORS, Chips>| {
                contramap::<_, { Transport::Tdma }, (), _>(device, (branch
                    .view()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at), tile.view_mut()));
            };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device, tile: &Tile<f32, R, W, VECTORS, Chips>, at: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (tile.view(), output
                    .view_mut()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W]>(at)));
        };
        let add = |device: &mut Device,
                   (rows, update): (
            &Tile<f32, R, W, VECTORS, Chips>,
            &Tile<bf16, R, W, VECTORS, Chips>,
        ),
                   sum: &mut Tile<f32, R, W, VECTORS, Chips>| {
            let held = contramap::<Held<R, W, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                rows.view(),
            );
            zip_with(
                device,
                ZipWith::<Tile<f32, R, W, VECTORS, Chips>>::on(|x, (gate, held)| {
                    x.mul(gate).add(held)
                }),
                (update.view(), (&gate, &held), sum.view_mut()),
            );
        };
        let mut first: Tile<f32, R, W, VECTORS, Chips> = DmTensor::new();
        let (mut update, mut next): (
            Tile<bf16, R, W, VECTORS, Chips>,
            Tile<bf16, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<f32, R, W, VECTORS, Chips>,
            Tile<f32, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        input_to_dm(&mut *device, 0, &mut first);
        branch_to_dm(&mut *device, 0, &mut update);
        // The first DMA owns this slot so rolled layers can reuse its address on refill.
        let mut second: Tile<f32, R, W, VECTORS, Chips> =
            if const { R::SIZE / TileRows::<W, VECTORS>::SIZE > 1 } {
                let loaded = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    input_tile(1),
                );
                branch_to_dm(&mut *device, 1, &mut next);
                loaded
            } else {
                DmTensor::new()
            };
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            add(&mut *device, (&first, &update), &mut kept);
            input_to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            branch_to_dm(&mut *device, (at + 2).min(tiles - 1), &mut update);
            store(&mut *device, &kept, at);
            add(&mut *device, (&second, &next), &mut held);
            input_to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            branch_to_dm(&mut *device, (at + 3).min(tiles - 1), &mut next);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE % 2 == 1 } {
            add(&mut *device, (&first, &update), &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

/// A zeroed data memory tensor, such as the start of a tiled reduction.
pub(crate) fn zero<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M,
>(
    device: &mut Device,
) -> DmTensor<D, Chips, Cluster, Slice, Elem> {
    let mut out: DmTensor<D, Chips, Cluster, Slice, Elem> = DmTensor::new();
    out.view_mut().memset(D::ZERO, &mut device.sub);
    out
}

/// `left + right` on `UNIT` in any common layout: FP32 inside, rounded once, both terms streamed
/// from data memory.
pub(crate) fn add<
    const UNIT: Tu,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
>(
    device: &mut Device,
    left: DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
    right: DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
) -> DmTensor<D, Chips, Cluster, Slice, Elem>
where
    Device: AsMut<TuContext<UNIT>>,
{
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "a sum takes a positive multiple of 8 elements a slice"
        );
    }
    // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
    let left = unsafe { left.reshape::<Chips, Cluster, Slice, Elements<Elem>>() };
    // SAFETY: as above.
    let right = unsafe { right.reshape::<Chips, Cluster, Slice, Elements<Elem>>() };
    let output = zip_with(
        device,
        ZipWith::<
            DmTensor<D, Chips, Cluster, Slice, Elements<Elem>>,
            Interleave<m![{ Elements<Elem> } / 8]>,
            UNIT,
        >::eights(|pair, ()| pair.zip_add()),
        (left, right, ()),
    );
    // SAFETY: inverse of the local flattening above.
    unsafe { output.reshape() }
}

/// `left + right` in FP32, not rounded: the second term waits in registers.
pub(crate) fn add_held<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
    Y: M,
>(
    device: &mut Device,
    left: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    right: &VrfTensor<f32, Chips, Cluster, Slice, Y>,
) -> DmTensor<f32, Chips, Cluster, Slice, Elem> {
    const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
    map(
        device,
        Map::<DmTensor<f32, _, _, _, _>, Packets<m![{ Elem } / 8], m![{ Elem } % 8]>>::on(|x| {
            x.narrow().add(right).widen()
        }),
        left.view(),
    )
}

/// `left + right + carried` in FP32, rounded once: the third term waits in registers.
pub(crate) fn add_carried<Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Y: M>(
    device: &mut Device,
    left: &DmTensor<bf16, Chips, Cluster, Slice, Elem>,
    right: &DmTensor<bf16, Chips, Cluster, Slice, Elem>,
    carried: &VrfTensor<f32, Chips, Cluster, Slice, Y>,
) -> DmTensor<bf16, Chips, Cluster, Slice, Elem> {
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "a sum takes a positive multiple of 8 elements a slice"
        );
    }
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, _, _, _, _>, Interleave<m![{ Elem } / 8]>>::eights(
            |pair, carried| pair.narrow().zip_add().widen().plus(carried),
        ),
        (left.view(), right.view(), carried),
    )
}

#[cfg(test)]
mod tests {
    use super::Add;
    use crate::Module;
    use crate::functional::normalization::adaptive::gated;
    use crate::functional::normalization::tests::{random, residual};
    use crate::functional::normalization::{RowMajor, Spread};
    use crate::primitives::hardware::layout::{Eight, Single};
    use crate::tensor::Chip;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Pinned = 1024];

    type Rows = HbmTensor<bf16, Chip, RowMajor<Pinned, Eight>>;

    fn terms(step: usize) -> Vec<bf16> {
        (0..Eight::SIZE * Pinned::SIZE)
            .map(|index| bf16::from_f32(((index * step) % 101) as f32 / 25.0 - 2.0))
            .collect()
    }

    // --8<-- [start:summed]
    /// The DM-resident add, round-tripped through HBM so the host can read it.
    #[device(chip = 1)]
    fn summed(device: &mut Device, lhs: &Rows, rhs: &Rows, output: &mut Rows) {
        let lhs: Spread<Pinned, Eight> = lhs.to_dm(&mut device.tdma);
        let rhs: Spread<Pinned, Eight> = rhs.to_dm(&mut device.tdma);
        Add.forward(&mut *device, (&lhs, &rhs))
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }
    // --8<-- [end:summed]

    #[tokio::test(flavor = "current_thread")]
    async fn adds_elementwise() {
        let mut device = crate::tests::open(summed.topology());
        let (lhs, rhs) = (terms(37), terms(53));
        let expected: Vec<f32> = lhs
            .iter()
            .zip(&rhs)
            .map(|(a, b)| a.to_f32() + b.to_f32())
            .collect();
        let lhs = HostTensor::<bf16, RowMajor<Pinned, Eight>>::from_vec(lhs)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rhs = HostTensor::<bf16, RowMajor<Pinned, Eight>>::from_vec(rhs)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output = HostTensor::<bf16, RowMajor<Pinned, Eight>>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(summed, (&mut device, &lhs, &rhs, &mut output))
            .await
            .unwrap();
        let got = output
            .to_host::<RowMajor<Pinned, Eight>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (got.to_f32() - expected).abs() <= 0.02,
                "index {index}: {} vs {expected}",
                got.to_f32()
            );
        }
    }

    axes![Quarters = 2048, Residual = 2048];

    #[device(chip = 1)]
    fn gated(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Residual, Quarters]>,
        branch: &HbmTensor<bf16, Chip, m![Residual, Quarters]>,
        gate: &HbmTensor<f32, Chip, m![Single, Quarters]>,
    ) -> HbmTensor<f32, Chip, m![Residual, Quarters]> {
        gated::Add.forward(device, (input, branch, gate))
    }

    /// A BF16 branch scaled by a per-feature gate adds to the FP32 residual in FP32, every row
    /// against the FP64 sum.
    #[tokio::test(flavor = "current_thread")]
    async fn adds_a_scaled_branch_in_fp32() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gated.topology());
        let inputs = residual(Residual::SIZE, Quarters::SIZE);
        let branch = random(Residual::SIZE * Quarters::SIZE, 0x1405_7b7e_f767_814f);
        let gate: Vec<f32> = random(Quarters::SIZE, 0x9e37_79b9_7f4a_7c15)
            .iter()
            .map(|v| v.to_f32() / 8.0)
            .collect();
        let input = HostTensor::<f32, m![Residual, Quarters]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let update = HostTensor::<bf16, m![Residual, Quarters]>::from_vec(branch.clone())
            .to_hbm::<Chip, m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let scale = HostTensor::<f32, m![Single, Quarters]>::from_vec(gate.clone())
            .to_hbm::<Chip, m![Single, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(gated, (&mut device, &input, &update, &scale))
            .await
            .unwrap()
            .to_host::<m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, got) in output.iter().enumerate() {
            let column = index % Quarters::SIZE;
            let expected = f64::from(inputs[index])
                + f64::from(gate[column]) * f64::from(branch[index].to_f32());
            assert!(
                (f64::from(*got) - expected).abs() <= expected.abs() * 1e-6 + 1e-6,
                "row {} column {column}: {got} vs {expected}",
                index / Quarters::SIZE
            );
        }
    }
}
