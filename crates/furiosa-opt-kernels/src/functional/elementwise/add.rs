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
impl<D: Float, S: M + 'static, P: M> Add for &(Rows<D, S, P>, Rows<D, S, P>) {
    type Output = Rows<D, S, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        let right = contramap::<Registers<S, P>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            right.view(),
        );
        let sum = zip_with(
            &mut *device,
            ZipWith::<Rows<f32, S, P>>::on(|x, y| x.add(y)),
            (left.view(), &right),
        );
        map(device, Map::<Rows<D, S, P>>::round(), sum)
    }
}

// --8<-- [start:add]
/// HBM inputs and output retain their element type and physical layout.
impl<D: Float, S: Cells, P: M> Add for (&HbmTensor<D, P, S>, &HbmTensor<D, P, S>) {
    type Output = HbmTensor<D, P, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        Window::<S>::combine::<_, false, P>(device, left, right)
    }
}

/// DM rows accumulate in f32 and round the result to bf16.
impl<Hidden: AxisName, R: AxisName, P: M + 'static> Add
    for (&Spread<Hidden, R, P>, &Spread<Hidden, R, P>)
{
    type Output = Spread<Hidden, R, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (lhs, rhs) = self;
        type Operand<Hidden, R, P> =
            VrfTensor<f32, P, Cluster, FeatureSlices<Hidden>, Element<Hidden, R>>;
        let rhs = contramap::<Operand<Hidden, R, P>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            rhs.view(),
        );
        map(
            device,
            Map::<Spread<Hidden, R, P>, Own<Element<Hidden, R>>>::on(|x| x.plus(&rhs)),
            lhs.view(),
        )
    }
}

// --8<-- [end:add]

/// `base[w] + x[r, w] * scalar` over `[R, W]` rows.
impl<R: AxisName, W: AxisName, C: M> AddCmul
    for (
        &HbmTensor<f32, C, m![W]>,
        &HbmTensor<f32, C, m![R, W]>,
        &HbmTensor<f32, C, m![1]>,
    )
{
    type Output = HbmTensor<f32, C, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        #[derive(Clone, Debug)]
        struct Pad8<W>(core::marker::PhantomData<W>);
        impl<W: AxisName> AxisName for Pad8<W> {
            const NAME: Ident = Ident::new("Pad8");
            const SIZE: usize = W::SIZE.next_multiple_of(8);
        }
        const { assert!(R::SIZE <= 256) };
        type P8<W> = Symbol<Pad8<W>>;
        type RowTile<R, W, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W]>;
        type PaddedTile<R, W, C> =
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W # ({ P8<W> })]>;
        let (base, x, scale) = self;
        let x_dm = contramap::<RowTile<R, W, C>, { Transport::Tdma }, (), _>(&mut *device, x);
        let b_dm = contramap::<
            DmTensor<f32, C, BroadcastClusters, m![256], m![W]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, base);
        let b_vrf_all = contramap::<
            VrfTensor<f32, C, BroadcastClusters, m![256], m![W # ({ P8<W> })]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(
            &mut *device,
            view::pad::<m![W # ({ P8<W> })], _>(b_dm.view()),
        );
        let b_vrf: VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![W # ({ P8<W> })]> =
            view::relabel(b_vrf_all);
        let s_dm = contramap::<
            DmTensor<f32, C, BroadcastClusters, m![256], m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, view::pad::<m![1 # 8], _>(scale.view()));
        let s_vrf = contramap::<
            VrfTensor<f32, C, BroadcastClusters, m![256], m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, s_dm.view());
        let s_vrf: VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![1 # 8]> =
            view::relabel(s_vrf);
        let scaled = zip_with(
            &mut *device,
            ZipWith::<PaddedTile<R, W, C>>::on(|v, s| v.mul(s)),
            (view::pad::<m![W # ({ P8<W> })], _>(x_dm.view()), &s_vrf),
        );
        let sum = zip_with(
            &mut *device,
            ZipWith::<PaddedTile<R, W, C>>::on(|a, b| a.add(b)),
            (scaled.view(), &b_vrf),
        );
        let mut res: HbmTensor<f32, C, m![R, W]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (sum.view().unpad::<m![W]>(), res.view_mut()),
        );
        res
    }
}

/// Elementwise `x + VAL` over an FP32 `[R, W]` tensor.
impl<R: AxisName, W: AxisName, C: M, const VAL: usize> Add
    for (&HbmTensor<f32, C, m![R, W]>, F32<VAL>)
{
    type Output = HbmTensor<f32, C, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        #[derive(Clone, Debug)]
        struct Pad8<W>(core::marker::PhantomData<W>);
        impl<W: AxisName> AxisName for Pad8<W> {
            const NAME: Ident = Ident::new("Pad8");
            const SIZE: usize = W::SIZE.next_multiple_of(8);
        }
        const { assert!(R::SIZE <= 256) };
        type P8<W> = Symbol<Pad8<W>>;
        type RowTile<R, W, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W]>;
        type PaddedTile<R, W, C> =
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W # ({ P8<W> })]>;
        let (x, val) = self;
        let offset = f32::from(val);
        let x_dm = contramap::<RowTile<R, W, C>, { Transport::Tdma }, (), _>(&mut *device, x);
        let out = map(
            &mut *device,
            Map::<PaddedTile<R, W, C>>::on(|v| v.add(offset)),
            view::pad::<m![W # ({ P8<W> })], _>(x_dm.view()),
        );
        let mut res: HbmTensor<f32, C, m![R, W]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (out.view().unpad::<m![W]>(), res.view_mut()),
        );
        res
    }
}

/// `(h[r, s, d].float() + gate[r, s] * value[r, d].float()).to(bf16)` over `Streams` copies.
impl<R: AxisName, Streams: AxisName, Hidden: AxisName, C: M> AddCmul
    for (
        &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        &HbmTensor<f32, C, m![R, Streams]>,
        &HbmTensor<bf16, C, m![R, Hidden]>,
    )
{
    type Output = HbmTensor<bf16, C, m![R, Streams, Hidden]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256);
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(512));
        };
        type Tile<D, R, Hidden, C> =
            DmTensor<D, C, BroadcastClusters, m![R # 256], m![Hidden % 512]>;
        type ScalarDm<R, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![1 # 8]>;
        type Order<Hidden> = Packets<m![Hidden % 512 / 8], m![Hidden % 8]>;

        let (h, gate, value) = self;
        let h_c = view::relabel::<
            HbmTensorView<'_, bf16, C, m![R, Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(h.view());
        let v_c = view::relabel::<HbmTensorView<'_, bf16, C, m![R, Hidden / 512, Hidden % 512]>, _>(
            value.view(),
        );
        let gate_dm = contramap::<
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Streams]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, gate);
        let gate_pad_dm: DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Streams # 8]> = map(
            &mut *device,
            Map::<DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Streams # 8]>>::on(|v| v),
            view::pad::<m![Streams # 8], _>(gate_dm.view()),
        );
        let gate_pad = contramap::<HbmTensor<f32, C, m![R, Streams # 8]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &gate_pad_dm,
        );
        let mut out: HbmTensor<bf16, C, m![R, Streams, Hidden / 512, Hidden % 512]> = hbm();

        for chunk in 0..Hidden::SIZE / 512 {
            let v_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![R, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(v_c.clone(), chunk),
            );
            for s in 0..Streams::SIZE {
                let g_dm = contramap::<ScalarDm<R, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<m![Streams # 8], 1, m![R, Streams # 8 = 1 # 8], _>(
                        gate_pad.view(),
                        s,
                    ),
                );
                let g_vrf = contramap::<
                    VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(&mut *device, g_dm.view());
                let hs = view::tile::<
                    m![Streams],
                    1,
                    m![R, Streams = 1 # Streams, Hidden / 512, Hidden % 512],
                    _,
                >(h_c.clone(), s);
                let h_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<
                        m![Hidden / 512],
                        1,
                        m![
                            R,
                            Streams = 1 # Streams,
                            Hidden / 512 = 1 # (Hidden / 512),
                            Hidden % 512
                        ],
                        _,
                    >(hs, chunk),
                );
                let scaled_v: Tile<f32, R, Hidden, C> = map(
                    &mut *device,
                    Map::<Tile<f32, R, Hidden, C>, Order<Hidden>>::on(|v| v.fp(|v| v.mul(&g_vrf))),
                    v_tile.view(),
                );
                let scaled_vrf = contramap::<
                    VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![Hidden % 512]>,
                    { Transport::Direct(Tu::Sub) },
                    Order<Hidden>,
                    _,
                >(&mut *device, scaled_v.view());
                let sum = zip_with(
                    &mut *device,
                    ZipWith::<Tile<f32, R, Hidden, C>>::on(|a, b| a.add(b)),
                    (h_tile.view(), &scaled_vrf),
                );
                let rounded: Tile<bf16, R, Hidden, C> = map(
                    &mut *device,
                    Map::<Tile<bf16, R, Hidden, C>, Order<Hidden>>::on(|v| v),
                    sum.view(),
                );
                let out_s = view::tile::<
                    m![Streams],
                    1,
                    m![R, Streams = 1 #{!} Streams, Hidden / 512, Hidden % 512],
                    _,
                >(out.view_mut(), s);
                contramap::<_, { Transport::Tdma }, (), _>(
                    &mut *device,
                    (
                        rounded.view(),
                        view::tile::<
                            m![Hidden / 512],
                            1,
                            m![
                                R,
                                Streams = 1 #{!} Streams,
                                Hidden / 512 = 1 #{!} (Hidden / 512),
                                Hidden % 512
                            ],
                            _,
                        >(out_s, chunk),
                    ),
                );
            }
        }
        view::relabel(out)
    }
}

/// `x + gate * branch` per row of an FP32 residual and a BF16 branch, FP32 inside and out, a tile
/// at a time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<W: AxisName, R: AxisName, P: M> AddCmul
    for (
        &HbmTensor<f32, P, m![R, W]>,
        &HbmTensor<bf16, P, m![R, W]>,
        &HbmTensor<f32, P, m![Single, W]>,
    )
{
    type Output = HbmTensor<f32, P, m![R, W]>;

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
        let in_dm = contramap::<Tile<f32, R, W, VECTORS, P>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, P, m![W]>, _>(gate.view()),
        );
        type Held<R, W, P> = Operand<f32, R, W, VECTORS, P>;
        let gate = contramap::<Held<R, W, P>, { Transport::Direct(Tu::Sub) }, (), _>(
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
                           tile: &mut Tile<f32, R, W, VECTORS, P>| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (input_tile(at), tile.view_mut()));
        };
        let branch_to_dm =
            |device: &mut Device, at: usize, tile: &mut Tile<bf16, R, W, VECTORS, P>| {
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
        let mut store = |device: &mut Device, tile: &Tile<f32, R, W, VECTORS, P>, at: usize| {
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
            &Tile<f32, R, W, VECTORS, P>,
            &Tile<bf16, R, W, VECTORS, P>,
        ),
                   sum: &mut Tile<f32, R, W, VECTORS, P>| {
            let held = contramap::<Held<R, W, P>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                rows.view(),
            );
            zip_with(
                device,
                ZipWith::<Tile<f32, R, W, VECTORS, P>>::on(|x, (gate, held)| x.mul(gate).add(held)),
                (update.view(), (&gate, &held), sum.view_mut()),
            );
        };
        let mut first: Tile<f32, R, W, VECTORS, P> = dm();
        let (mut update, mut next): (Tile<bf16, R, W, VECTORS, P>, Tile<bf16, R, W, VECTORS, P>) =
            (dm(), dm());
        let (mut kept, mut held): (Tile<f32, R, W, VECTORS, P>, Tile<f32, R, W, VECTORS, P>) =
            (dm(), dm());
        input_to_dm(&mut *device, 0, &mut first);
        branch_to_dm(&mut *device, 0, &mut update);
        // The first DMA owns this slot so rolled layers can reuse its address on refill.
        let mut second: Tile<f32, R, W, VECTORS, P> =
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
impl<const UNIT: Tu, D: Float, P: M, C: M, S: M, E: Cells> Add
    for (
        Unit<UNIT>,
        (
            DmTensorView<'_, D, P, C, S, E>,
            DmTensorView<'_, D, P, C, S, E>,
        ),
    )
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Output = DmTensor<D, P, C, S, E>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (_, (left, right)) = self;
        const {
            assert!(
                E::SIZE > 0 && E::SIZE.is_multiple_of(8),
                "a sum takes a positive multiple of 8 elements a slice"
            );
        }
        let (left, right) = (view::flatten(left), view::flatten(right));
        let output =
            zip_with(
                device,
                ZipWith::<
                    DmTensor<D, P, C, S, Elements<E>>,
                    Interleave<m![{ Elements<E> } / 8]>,
                    UNIT,
                >::eights(|pair| pair.zip_add()),
                (left, right),
            );
        view::unflatten(output)
    }
}

impl<D: Float, P: M, C: M, S: M, E: Cells> Add
    for (
        DmTensorView<'_, D, P, C, S, E>,
        DmTensorView<'_, D, P, C, S, E>,
    )
{
    type Output = DmTensor<D, P, C, S, E>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).forward(device)
    }
}

/// Every row's index moved by `offset`.
impl<R: AxisName, P: M> Add for (&HbmTensor<i32, P, m![R]>, i32) {
    type Output = HbmTensor<i32, P, m![R]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        type Indices<P, R> = DmTensor<i32, P, BroadcastClusters, BroadcastSlices, m![R]>;
        let (indices, offset) = self;
        let indices = contramap::<Indices<P, R>, { Transport::Tdma }, (), _>(device, indices);
        let moved = map(
            &mut *device,
            Map::<Indices<P, R>, Packets<m![R / 8], m![R % 8]>>::words(|index| index.add(offset)),
            indices.view(),
        );
        contramap::<HbmTensor<i32, P, m![R]>, { Transport::Tdma }, (), _>(device, &moved)
    }
}

/// `(x + y) * scale` on every row of each block.
impl<C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, P: M> Add
    for (
        &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, P>,
        &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, P>,
        f32,
    )
{
    type Output = Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (x, y, scale) = self;
        zip_with(
            device,
            ZipWith::<
                Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, P>,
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
