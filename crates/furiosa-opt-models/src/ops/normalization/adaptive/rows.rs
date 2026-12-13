//! The modulated norm and the gated residual passes of packed rows in HBM, a row a group of slices.
//!
//! - A strip of rows puts each cluster's half of it one row a group of slices, each slice one
//!   contiguous run of the row's features in whole 256-byte bursts, so every transfer moves
//!   aligned runs and a row's statistic reduces over the slices of its group.
//! - Strips are 64 rows (`Wide`), or 16 (`Narrow`) for a span whose edge falls inside a 64-row
//!   strip, as a sequence split over chips has.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{TableRow, feature_vrf, gated_pairs, modulated_gain, norm_pairs, table_row};
use crate::Op;
use crate::ops::index::packed::{Rows, Table};
use crate::ops::normalization::{Lanes, Root, Squares};
use crate::specialize::diffusion::{Run, Spread};

#[derive(Clone, Debug)]
pub(crate) struct Lines<E, const ROWS: usize, const SLICES: usize>(PhantomData<E>);

pub(crate) type Wide<W> = Lines<Run<W>, 32, 8>;
pub(crate) type Narrow<W> = Lines<Spread<W>, 8, 32>;

impl<E: AxisName, const ROWS: usize, const SLICES: usize> AxisName for Lines<E, ROWS, SLICES> {
    const NAME: Ident = Ident::new("Lines");
    const SIZE: usize = {
        assert!(
            ROWS * SLICES == 256,
            "the rows a cluster holds fill its 256 slices"
        );
        2 * ROWS
    };
}

#[derive(Clone, Debug)]
struct Bands<R, L>(PhantomData<(R, L)>);

impl<R: AxisName, L: AxisName> AxisName for Bands<R, L> {
    const NAME: Ident = Ident::new("Bands");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(L::SIZE));
        R::SIZE / L::SIZE
    };
}

type Banded<R, L, W> = m![{ Symbol<Bands<R, L>> }, { Symbol<L> }, W];
type Half<E, const ROWS: usize, const SLICES: usize> =
    m![{ Symbol<Lines<E, ROWS, SLICES>> } / { ROWS }];
type Slices<W, E, const ROWS: usize, const SLICES: usize> =
    m![{ Symbol<Lines<E, ROWS, SLICES>> } % { ROWS }, W / ({ Symbol<E> }) # { SLICES }];
pub(super) type Part<D, W, X, E, const ROWS: usize, const SLICES: usize> =
    DmTensor<D, X, Half<E, ROWS, SLICES>, Slices<W, E, ROWS, SLICES>, m![W % ({ Symbol<E> })]>;
type Operand<W, X, E, const ROWS: usize, const SLICES: usize> =
    VrfTensor<f32, X, Half<E, ROWS, SLICES>, Slices<W, E, ROWS, SLICES>, m![W % ({ Symbol<E> })]>;
type RowOperand<W, X, E, const ROWS: usize, const SLICES: usize> =
    VrfTensor<f32, X, Half<E, ROWS, SLICES>, Slices<W, E, ROWS, SLICES>, m![1 # 8]>;
type Quarters<W, E> = Lanes<
    m![W % ({ Symbol<E> }) / 8],
    m![W % 8],
    m![W % ({ Symbol<E> }) / 8, W % 8 / 4 % 2],
    m![W % 4],
>;

impl<E, const ROWS: usize, const SLICES: usize> Lines<E, ROWS, SLICES> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<E: AxisName, const ROWS: usize, const SLICES: usize> Lines<E, ROWS, SLICES> {
    pub(crate) fn clear<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        output: &mut Rows<R, W, X>,
        first: usize,
        count: usize,
    ) {
        if count > 0 {
            let mut zero: Part<bf16, W, X, E, ROWS, SLICES> = DmTensor::new();
            zero.view_mut()
                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
            for index in 0..count {
                self.forward(device, (&zero, &mut *output, first + index));
            }
        }
    }
}

impl<R: AxisName, W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<(
        &Rows<R, W, X>,
        usize,
        &mut Part<bf16, W, X, E, ROWS, SLICES>,
    )> for Lines<E, ROWS, SLICES>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, at, part): (
            &Rows<R, W, X>,
            usize,
            &mut Part<bf16, W, X, E, ROWS, SLICES>,
        ),
    ) {
        // SAFETY: the tiles split the row axis in row order; every cell keeps its address.
        unsafe { rows.view().reshape::<X, Banded<R, Self, W>>() }
            .tile::<m![{ Symbol<Bands<R, Self>> }], 1, m![
                { Symbol<Bands<R, Self>> } = 1 # ({ Symbol<Bands<R, Self>> }),
                { Symbol<Self> },
                W
            ]>(at)
            .to_dm_view(&mut device.tdma, part.view_mut());
    }
}

impl<R: AxisName, W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<(
        &Part<bf16, W, X, E, ROWS, SLICES>,
        &mut Rows<R, W, X>,
        usize,
    )> for Lines<E, ROWS, SLICES>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (part, rows, at): (
            &Part<bf16, W, X, E, ROWS, SLICES>,
            &mut Rows<R, W, X>,
            usize,
        ),
    ) {
        part.view().to_hbm_view(
            &mut device.tdma,
            // SAFETY: the tiles split the row axis in row order; every cell keeps its address.
            unsafe { rows.view_mut().reshape::<X, Banded<R, Self, W>>() }.tile::<m![
                { Symbol<Bands<R, Self>> }
            ], 1, m![
                { Symbol<Bands<R, Self>> } = 1 #{!} ({ Symbol<Bands<R, Self>> }),
                { Symbol<Self> },
                W
            ]>(at),
        );
    }
}

impl<W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<HbmTensorView<'_, bf16, X, TableRow<W>>> for Lines<E, ROWS, SLICES>
{
    type Output = Operand<W, X, E, ROWS, SLICES>;

    fn forward(
        &self,
        device: &mut Device,
        vector: HbmTensorView<'_, bf16, X, TableRow<W>>,
    ) -> Self::Output {
        let in_dm: Part<bf16, W, X, E, ROWS, SLICES> = vector.to_dm(&mut device.tdma);
        feature_vrf::<W, E, X, Half<E, ROWS, SLICES>, Slices<W, E, ROWS, SLICES>>(
            device,
            in_dm.view(),
        )
    }
}

impl<
    W: AxisName,
    X: M,
    E: AxisName,
    const ROWS: usize,
    const SLICES: usize,
    const EPSILON: usize,
    G,
>
    Op<(
        &Part<bf16, W, X, E, ROWS, SLICES>,
        &super::AdaptiveRms<W, EPSILON, X, G>,
    )> for Lines<E, ROWS, SLICES>
{
    type Output = RowOperand<W, X, E, ROWS, SLICES>;

    fn forward(
        &self,
        device: &mut Device,
        (part, _): (
            &Part<bf16, W, X, E, ROWS, SLICES>,
            &super::AdaptiveRms<W, EPSILON, X, G>,
        ),
    ) -> Self::Output {
        let variance: DmTensor<
            f32,
            X,
            Half<E, ROWS, SLICES>,
            m![{ Symbol<Self> } % { ROWS }, { Broadcast<SLICES> }],
            m![1 # 8],
        > = Squares::<Quarters<W, E>, W, m![1], m![W / ({ Symbol<E> })], EPSILON>::of(
            &mut device.main,
            part.view(),
        )
        .vector_inter_slice_reduce::<m![{ Symbol<Self> } % { ROWS }, { Broadcast<SLICES> }], m![1]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        // SAFETY: every slice of a group holds its row's statistic; each row keeps its address.
        let variance: DmTensor<
            f32,
            X,
            Half<E, ROWS, SLICES>,
            Slices<W, E, ROWS, SLICES>,
            m![1 # 8],
        > = unsafe { variance.reshape() };
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, variance.view(), |square| square).to_vrf()
    }
}

impl<W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<(
        &Part<bf16, W, X, E, ROWS, SLICES>,
        (
            &RowOperand<W, X, E, ROWS, SLICES>,
            &Operand<W, X, E, ROWS, SLICES>,
            &Operand<W, X, E, ROWS, SLICES>,
        ),
        &mut Part<bf16, W, X, E, ROWS, SLICES>,
    )> for Lines<E, ROWS, SLICES>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (part, (inverse, gain, shift), output): (
            &Part<bf16, W, X, E, ROWS, SLICES>,
            (
                &RowOperand<W, X, E, ROWS, SLICES>,
                &Operand<W, X, E, ROWS, SLICES>,
                &Operand<W, X, E, ROWS, SLICES>,
            ),
            &mut Part<bf16, W, X, E, ROWS, SLICES>,
        ),
    ) {
        device
            .main
            .begin(part.view())
            .fetch::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![W % ({ Symbol<E> }) / 8, W % 8 / 4 % 2], m![W % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
            .vector_fp_binary(FpBinaryOp::AddF, shift)
            .vector_widen_concat::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .vector_final()
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit_view(output.view_mut());
    }
}

impl<
    R: AxisName,
    W: AxisName,
    X: M,
    E: AxisName,
    const ROWS: usize,
    const SLICES: usize,
    const EPSILON: usize,
    G,
>
    Op<(
        &Rows<R, W, X>,
        &mut Rows<R, W, X>,
        &super::AdaptiveRms<W, EPSILON, X, G>,
        &(Table<W, X>, Table<W, X>),
        (usize, usize, usize),
    )> for Lines<E, ROWS, SLICES>
where
    G: Borrow<HbmTensor<bf16, X, m![W]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output, norm, (shift, scale), (first, tiles, index)): (
            &Rows<R, W, X>,
            &mut Rows<R, W, X>,
            &super::AdaptiveRms<W, EPSILON, X, G>,
            &(Table<W, X>, Table<W, X>),
            (usize, usize, usize),
        ),
    ) {
        let gain = modulated_gain::<W, E, X, Half<E, ROWS, SLICES>, Slices<W, E, ROWS, SLICES>>(
            device,
            norm.weight.tensor().view(),
            table_row(scale, index),
        );
        let shift = self.forward(&mut *device, table_row(shift, index));
        norm_pairs(
            device,
            self,
            (input, output),
            (norm, &gain, &shift),
            (first, tiles),
            || Part::<bf16, W, X, E, ROWS, SLICES>::new(),
        );
    }
}

impl<W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<(
        (
            &Part<bf16, W, X, E, ROWS, SLICES>,
            &Part<bf16, W, X, E, ROWS, SLICES>,
        ),
        &Operand<W, X, E, ROWS, SLICES>,
        &mut Part<bf16, W, X, E, ROWS, SLICES>,
    )> for Lines<E, ROWS, SLICES>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((input, branch), gate, output): (
            (
                &Part<bf16, W, X, E, ROWS, SLICES>,
                &Part<bf16, W, X, E, ROWS, SLICES>,
            ),
            &Operand<W, X, E, ROWS, SLICES>,
            &mut Part<bf16, W, X, E, ROWS, SLICES>,
        ),
    ) {
        let scaled: Operand<W, X, E, ROWS, SLICES> = device
            .main
            .begin(branch.view())
            .fetch::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![W % ({ Symbol<E> }) / 8, W % 8 / 4 % 2], m![W % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gate)
            .vector_widen_concat::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        device
            .main
            .begin(input.view())
            .fetch::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![W % ({ Symbol<E> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &scaled)
            .vector_final()
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit_view(output.view_mut());
    }
}

impl<R: AxisName, W: AxisName, X: M, E: AxisName, const ROWS: usize, const SLICES: usize>
    Op<(
        &Rows<R, W, X>,
        &Rows<R, W, X>,
        &mut Rows<R, W, X>,
        &Table<W, X>,
        (usize, usize, usize),
    )> for Lines<E, ROWS, SLICES>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, output, gate, (first, tiles, index)): (
            &Rows<R, W, X>,
            &Rows<R, W, X>,
            &mut Rows<R, W, X>,
            &Table<W, X>,
            (usize, usize, usize),
        ),
    ) {
        let gate = self.forward(&mut *device, table_row(gate, index));
        gated_pairs(
            device,
            self,
            (input, branch, output),
            &gate,
            (first, tiles),
            || Part::<bf16, W, X, E, ROWS, SLICES>::new(),
        );
    }
}
