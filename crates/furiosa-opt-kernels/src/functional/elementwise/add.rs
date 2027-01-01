//! Elementwise sums, in FP32 and rounded once.

use super::{Add, AddCmul, Elements as Part, Flat, Registers, Rows, Window};
use crate::functional::convolution::frames::{Blocked, Row, Span};
use crate::functional::normalization::{
    Cluster, Element, FeatureSlices, Operand, Spread, Tile, TileRows,
};
use crate::primitives::order::{Lanes as _, Own, Packets};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, Unit, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::{BroadcastClusters, BroadcastSlices, Single};
use crate::tensor::scalar::{F32, Float};
use crate::tensor::{dm, hbm, prelude::*, view};

type Elements<E> = m![{ Symbol<Flat<E>> }];

/// The FP32 vectors of the features the add keeps in its registers: the gate and the residual.
const VECTORS: usize = 2;

/// One ordinary pointwise window from each operand, preserving the HBM mapper's rounding.
impl<D: Float, S: M + 'static, Chips: M> Add for &(Rows<D, S, Chips>, Rows<D, S, Chips>) {
    type Output = Rows<D, S, Chips>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        let right = contramap::<Registers<S, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            right.view(),
        );
        let sum = zip_with(
            &mut *device,
            ZipWith::<Rows<f32, S, Chips>>::on(|x, y| x.add(y)),
            (left.view(), &right),
        );
        map(device, Map::<Rows<D, S, Chips>>::round(), sum)
    }
}

// --8<-- [start:add]
/// HBM inputs and output retain their element type and physical layout.
impl<D: Float, S: Cells, Chips: M> Add for (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>) {
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        Window::<S>::combine::<_, false, Chips>(device, left, right)
    }
}

/// DM rows accumulate in f32 and round the result to bf16.
impl<Hidden: AxisName, Rows: AxisName, Chips: M + 'static> Add
    for (&Spread<Hidden, Rows, Chips>, &Spread<Hidden, Rows, Chips>)
{
    type Output = Spread<Hidden, Rows, Chips>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (lhs, rhs) = self;
        type Operand<Hidden, Rows, Chips> =
            VrfTensor<f32, Chips, Cluster, FeatureSlices<Hidden>, Element<Hidden, Rows>>;
        let rhs = contramap::<Operand<Hidden, Rows, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            rhs.view(),
        );
        map(
            device,
            Map::<Spread<Hidden, Rows, Chips>, Own<Element<Hidden, Rows>>>::on(|x| x.plus(&rhs)),
            lhs.view(),
        )
    }
}

// --8<-- [end:add]

/// `x + gate * branch` per row of an FP32 residual and a BF16 branch, FP32 inside and out, a tile
/// at a time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<W: AxisName, R: AxisName, Chips: M> AddCmul
    for (
        &HbmTensor<f32, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<f32, Chips, m![Single, W]>,
    )
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, branch, gate) = self;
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
            view::relabel::<HbmTensorView<_, Chips, m![W]>, _>(gate.view()),
        );
        type Held<R, W, Chips> = Operand<f32, R, W, VECTORS, Chips>;
        let gate = contramap::<Held<R, W, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            in_dm.view(),
        );
        let input_tile = |at| {
            view::tile::<
                m![R / ({ T<W> })],
                1,
                m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W],
                _,
            >(input.view(), at)
        };
        let input_to_dm = |device: &mut Device,
                           at: usize,
                           tile: &mut Tile<f32, R, W, VECTORS, Chips>| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (input_tile(at), tile.view_mut()));
        };
        let branch_to_dm =
            |device: &mut Device, at: usize, tile: &mut Tile<bf16, R, W, VECTORS, Chips>| {
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::tile::<
                            m![R / ({ T<W> })],
                            1,
                            m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W],
                            _,
                        >(branch.view(), at),
                        tile.view_mut(),
                    ),
                );
            };
        let mut output = hbm();
        let mut store = |device: &mut Device, tile: &Tile<f32, R, W, VECTORS, Chips>, at: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    tile.view(),
                    view::tile::<
                        m![R / ({ T<W> })],
                        1,
                        m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W],
                        _,
                    >(output.view_mut(), at),
                ),
            );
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
        let mut first: Tile<f32, R, W, VECTORS, Chips> = dm();
        let (mut update, mut next): (
            Tile<bf16, R, W, VECTORS, Chips>,
            Tile<bf16, R, W, VECTORS, Chips>,
        ) = (dm(), dm());
        let (mut kept, mut held): (
            Tile<f32, R, W, VECTORS, Chips>,
            Tile<f32, R, W, VECTORS, Chips>,
        ) = (dm(), dm());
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
                dm()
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

/// `left + right` on `UNIT` in any common layout: FP32 inside, rounded once, both terms streamed
/// from data memory.
impl<const UNIT: Tu, D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static> Add
    for (
        Unit<UNIT>,
        (
            DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
            DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
        ),
    )
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (_, (left, right)) = self;
        const {
            assert!(
                Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
                "a sum takes a positive multiple of 8 elements a slice"
            );
        }
        let (left, right) = (view::flatten(left), view::flatten(right));
        let output = zip_with(
            device,
            ZipWith::<
                DmTensor<D, Chips, Cluster, Slice, Elements<Elem>>,
                Interleave<m![{ Elements<Elem> } / 8]>,
                UNIT,
            >::eights(|pair| pair.zip_add()),
            (left, right),
        );
        view::unflatten(output)
    }
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static> Add
    for (
        DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
        DmTensorView<'_, D, Chips, Cluster, Slice, Elem>,
    )
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).forward(device)
    }
}

/// Every row's index moved by `offset`.
impl<R: AxisName, Chips: M> Add for (&HbmTensor<i32, Chips, m![R]>, i32) {
    type Output = HbmTensor<i32, Chips, m![R]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        type Indices<Chips, R> = DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![R]>;
        let (indices, offset) = self;
        let indices = contramap::<Indices<Chips, R>, { Transport::Tdma }, (), _>(device, indices);
        let moved = map(
            &mut *device,
            Map::<Indices<Chips, R>, Packets<m![R / 8], m![R % 8]>>::words(|index| {
                index.add(offset)
            }),
            indices.view(),
        );
        contramap::<HbmTensor<i32, Chips, m![R]>, { Transport::Tdma }, (), _>(device, &moved)
    }
}

/// `(x + y) * scale` on every row of each block.
impl<C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M> Add
    for (
        &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        f32,
    )
{
    type Output = Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (x, y, scale) = self;
        zip_with(
            device,
            ZipWith::<
                Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
                Interleave<m![{ Row<Span<ROWS, BLOCK, LIVE>> }, C / 8]>,
            >::eights(|pair| pair.fp(|pair| pair.zip_add().mul(scale))),
            (x.view(), y.view()),
        )
    }
}

/// `input + factor * x`, one input and one factor for every element, held between two bounds: an
/// image from `[-1, 1]` to unit range.
impl<S, const INPUT: usize, const FACTOR: usize, const LOWER: usize, const UPPER: usize> AddCmul
    for (
        F32<INPUT>,
        &HbmTensor<f32, m![1], S>,
        F32<FACTOR>,
        (F32<LOWER>, F32<UPPER>),
    )
where
    S: Cells,
{
    type Output = HbmTensor<f32, m![1], S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        Window::<S>::map(device, self.1, |device, x| {
            map(
                device,
                Map::<Rows<f32, S>, Own<Part<S>>>::on(|x| {
                    x.fp(|x| x.mul(f32::from(F32::<FACTOR>)).add(f32::from(F32::<INPUT>)))
                        .max(f32::from(F32::<LOWER>))
                        .min(f32::from(F32::<UPPER>))
                }),
                x.view(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::functional::normalization::tests::{random, residual};
    use crate::functional::normalization::{RowMajor, Spread};
    use crate::modules::elementwise::Add;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::Chip;
    use crate::tensor::layout::{Eight, Single};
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
        let lhs = contramap::<Spread<Pinned, Eight>, { Transport::Tdma }, (), _>(device, lhs);
        let rhs = contramap::<Spread<Pinned, Eight>, { Transport::Tdma }, (), _>(device, rhs);
        let sum = Add.forward(&mut *device, (&lhs, &rhs));
        contramap::<_, { Transport::Tdma }, (), _>(device, (sum.view(), output.view_mut()));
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
        Add.forward(device, (input, branch, gate))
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
