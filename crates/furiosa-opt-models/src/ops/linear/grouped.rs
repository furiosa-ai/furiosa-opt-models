//! BF16 row projections whose Linear retains K-grouped coefficients.

use core::borrow::Borrow;
use core::marker::PhantomData;

use super::Linear;
use super::rows::{KeptDm, QuantizedRows, RowDm};
use crate::Op;
use crate::ops::collective::Pieces;
use crate::ops::pointwise::SwiGlu;
use crate::ops::swiglu::GateUp;
use crate::tensor::form::fp8;
use crate::tensor::form::grouped::{DefaultTile, Grouped, Layout, Packets};
use crate::tensor::live::{BlockPrefix, Live, Small};
use crate::tensor::memory::Dm;
use crate::tensor::parallel::Shard;
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

/// Marker format tying [`GroupedFp8`] weights to their packed row-tile height.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct PackedTile<Tile = DefaultTile>(PhantomData<Tile>);

/// Marks a projection whose HBM output is grouped by [`super::KeptOutputs`] for contiguous K reads.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct GroupedOut<T>(pub T);

pub type GroupedFp8<In, Out, Chips = m![1], Tile = DefaultTile> = fp8::Rows<
    m![In],
    m![Out],
    HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>,
    HbmTensor<f32, Chips, m![Out]>,
    PackedTile<Tile>,
>;

impl<In: AxisName, Out: AxisName, Chips: M, T, Tile: AxisName>
    Linear<In, Out, Chips, Grouped<In, Out, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    /// Number of weight passes for row envelope `R`.
    pub const fn passes<R: AxisName>() -> usize {
        <super::rows::Passes<In, Out, R> as AxisName>::SIZE
    }

    /// Loads the grouped DM weight slab for `pass` so callers can overlap slab transfers in plain Rust.
    pub(crate) fn load_slab<R: AxisName>(
        &self,
        device: &mut Device,
        pass: usize,
    ) -> super::rows::Weight<In, Out, R, Chips> {
        let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .load_slab(device, pass)
    }

    /// Contracts a checked prefix against a pre-loaded grouped weight `slab` for `pass`.
    pub(crate) fn contract_pass<R: AxisName, B: AxisName>(
        &self,
        device: &mut Device,
        slab: &super::rows::Weight<In, Out, R, Chips>,
        pass: usize,
        input: &BlockPrefix<&HbmTensor<bf16, Chips, m![R, In]>, R, B>,
        output: &mut HbmTensor<bf16, Chips, m![R, Out]>,
    ) {
        const {
            assert!(
                B::SIZE == Tile::SIZE,
                "grouped prefixes use Tile-row blocks"
            );
            assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        }
        let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .contract_pass::<bf16, _, _, _, _, B>(
                device,
                slab,
                pass,
                *input.value(),
                input.with(()),
                &mut super::rows::grouped::Output(output),
            );
    }
}

impl<'x, 'o, In: AxisName, Out: AxisName, R: AxisName, Chips: M, T, Tile: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) {
        let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .forward(device, (input, &mut super::rows::grouped::Output(output)));
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, T, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

/// Project a checked prefix into caller-owned storage. The grouped coefficient layout uses
/// `Tile`-row blocks; a different block size fails at compilation. Rows outside the returned
/// interval are untouched, and an empty prefix issues no row or coefficient transfer.
impl<'x, 'r, 'o, In: AxisName, Out: AxisName, R: AxisName, B: AxisName, Chips: M, T, Tile: AxisName>
    Op<(
        &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) -> Live<(), R> {
        const {
            assert!(
                B::SIZE == Tile::SIZE,
                "grouped prefixes use Tile-row blocks"
            );
            assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        }
        if input.blocks() > 0 {
            let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
            super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
                .contract_prefix::<bf16, _, _, _, _, B>(
                    device,
                    *input.value(),
                    input.with(()),
                    &mut super::rows::grouped::Output(output),
                );
        }
        input.interval()
    }
}

/// Allocate the usual row envelope and initialize only its checked work prefix. The owned result
/// carries that interval; allocation rows outside it are not initialized or exposed as work.
impl<'x, 'r, In: AxisName, Out: AxisName, R: AxisName, B: AxisName, Chips: M, T, Tile: AxisName>
    Op<&'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, Out]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
    ) -> Live<HbmTensor<bf16, Chips, m![R, Out]>, R> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output)).with(output)
    }
}

impl<In: AxisName, F: AxisName, Chips: M, T, Tile: AxisName>
    Linear<In, GateUp<F>, Chips, Grouped<In, GateUp<F>, Chips, T, Tile>>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, GateUp<F>, Tile>>>,
{
    pub fn swiglu_prefix<R: AxisName, B: AxisName>(
        &self,
        device: &mut Device,
        input: &BlockPrefix<&HbmTensor<bf16, Chips, m![R, In]>, R, B>,
    ) -> Live<HbmTensor<bf16, Chips, m![R, F]>, R> {
        const {
            assert!(
                B::SIZE == Tile::SIZE,
                "grouped prefixes use Tile-row blocks"
            );
            assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        }
        let mut output: HbmTensor<bf16, Chips, m![R, F]> = HbmTensor::new();
        if input.blocks() > 0 {
            if const { super::rows::grouped::can_fuse_swiglu::<In, F, R>() } {
                let weight = super::rows::grouped::PairedGateUp(self.affine.weight.tensor());
                super::rows::Projection::<In, GateUp<F>, R, Chips, (), bf16, _>::new(&weight, &())
                    .contract_prefix::<bf16, _, _, _, _, B>(
                    device,
                    *input.value(),
                    input.with(()),
                    &mut super::rows::grouped::SwiGluOutput(&mut output),
                );
            } else {
                let gate_up = self.forward(device, input);
                SwiGlu.forward(device, (&input.with(gate_up.value()), &mut output));
            }
        }
        input.interval().with(output)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, W, S, Tile: AxisName>
    Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    pub(crate) fn load_w8a8<R: AxisName>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, In]>,
    ) -> super::rows::grouped::W8A8Operand<In, Out, R, Chips, Tile> {
        use super::rows::{RowBlocks, Source};
        assert!(<RowBlocks<R> as AxisName>::SIZE == 1);
        const {
            assert!(crate::tensor::form::grouped::PacketK::<In, Out, Tile>::SIZE >= 8);
        }
        let mut dm = DmTensor::new();
        <HbmTensor<bf16, Chips, m![R, In]> as Source<In, Out, R, Chips>>::to_dm(
            input, device, 0, &mut dm,
        );
        let qscales = super::rows::grouped::row_max_w8a8::<In, Out, R, Chips, Tile, _>(device, &dm);
        super::rows::grouped::finish_w8a8::<In, Out, R, Chips, Tile, _>(device, &dm, &qscales)
    }

    pub(crate) fn forward_w8a8_kept_dm<R: AxisName>(
        &self,
        device: &mut Device,
        operand: &super::rows::grouped::W8A8Operand<In, Out, R, Chips, Tile>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_w8a8_kept_dm::<R>(device, operand)
    }

    pub(crate) fn forward_w8a8_grouped_kept_dm<R: AxisName, H: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), R, In % ({ Symbol<H> })]>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_w8a8_grouped_kept_dm::<R, H>(device, input)
    }

    pub(crate) fn store_kept_dm_hbm<R: AxisName>(
        device: &mut Device,
        kept: KeptDm<bf16, In, Out, R, Chips>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        super::rows::grouped::PackedFp8::<In, Out, Chips, Tile>::store_kept_dm_hbm::<R>(
            device, kept,
        )
    }

    pub(crate) fn forward_quantized_paired_c0_kept_dm<
        R: AxisName,
        const P: usize,
        const C0: usize,
    >(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, Chips>,
    ) -> super::rows::grouped::PairedKeptDm<In, Out, R, Chips, C0> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_paired_c0_kept_dm::<R, P, C0>(device, input)
    }

    pub(crate) fn forward_quantized_kept_dm_single<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, Chips>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_kept_dm_single(device, input)
    }

    pub(crate) fn forward_quantized_kept_dm_full<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, Chips>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_kept_dm(device, input)
    }

    pub(crate) fn load_w8a8_c0<R: AxisName, const C0: usize>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, In]>,
    ) -> super::rows::grouped::C0W8A8Operand<In, Out, R, Chips, C0> {
        super::rows::grouped::load_w8a8_c0::<In, Out, R, Chips, Tile, C0>(device, input)
    }

    pub(crate) fn load_w8a8_c0_gathered<R: AxisName, const C0: usize>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, In]>,
        offsets: &HbmTensor<
            i32,
            Chips,
            m![{ Symbol<super::rows::grouped::C0Rows<In, Out, R, C0>> }],
        >,
    ) -> super::rows::grouped::C0W8A8Operand<In, Out, R, Chips, C0> {
        super::rows::grouped::load_w8a8_c0_gathered::<In, Out, R, Chips, Tile, C0>(
            device, input, offsets,
        )
    }

    pub(crate) fn slab_c0<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
    ) -> super::rows::grouped::C0Slab<In, Out, R, Chips, C0, Tile> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.slab_c0::<R, C0>(device)
    }

    pub(crate) fn contract_w8a8_c0_slab<R: AxisName, const C0: usize>(
        device: &mut Device,
        slab: &super::rows::grouped::C0Slab<In, Out, R, Chips, C0, Tile>,
        operand: &super::rows::grouped::C0W8A8Operand<In, Out, R, Chips, C0>,
    ) -> super::rows::grouped::C0KeptDm<In, Out, R, Chips, C0> {
        super::rows::grouped::contract_w8a8_c0_slab::<In, Out, R, Chips, Tile, C0>(
            device, slab, operand,
        )
    }

    pub(crate) fn down_w8a8_c0_from_dm_slab<R: AxisName, const C0: usize>(
        device: &mut Device,
        slab: &super::rows::grouped::C0Slab<In, Out, R, Chips, C0, Tile>,
        in_dm: &super::rows::grouped::C0InDm<In, Out, R, Chips, C0>,
    ) -> super::rows::grouped::C0KeptDm<In, Out, R, Chips, C0> {
        super::rows::grouped::down_w8a8_c0_from_dm_slab::<In, Out, R, Chips, Tile, C0>(
            device, slab, in_dm,
        )
    }

    pub(crate) fn store_c0_hbm<R: AxisName, const C0: usize>(
        device: &mut Device,
        kept: &super::rows::grouped::C0KeptDm<In, Out, R, Chips, C0>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        super::rows::grouped::PackedFp8::<In, Out, Chips, Tile>::store_c0_hbm::<R, C0>(device, kept)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, W, S, Format>
    Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, Format>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    pub(crate) fn forward_quantized_halves_split<SRow: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<Pieces<SRow, 2>, In, P, Chips>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
    ) {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_halves_split(device, input, on_half_ready)
    }
    pub(crate) fn forward_quantized_quarters_split<SRow: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<Pieces<SRow, 2>, In, P, Chips>,
        on_qtr_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 4>> }]>,
        ),
    ) -> [HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 4>> }]>; 4]
    {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_quarters_split(device, input, on_qtr_ready)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>)>
    for GroupedOut<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<
        bf16,
        Chips,
        m![
            Out / ({ Symbol<super::KeptOutputs<In, Out, R>> }),
            R,
            Out % ({ Symbol<super::KeptOutputs<In, Out, R>> })
        ],
    >;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![R]>();
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        if const { super::rows::grouped::can_c0_shard::<In, Out, R, Tile>() } {
            if live <= 8 {
                weight.forward_w8a8_c0_heads::<R, super::KeptOutputs<In, Out, R>, 8>(device, input)
            } else if live <= 16 {
                weight.forward_w8a8_c0_heads::<R, super::KeptOutputs<In, Out, R>, 16>(device, input)
            } else if live <= 64 {
                weight.forward_w8a8_c0_heads::<R, super::KeptOutputs<In, Out, R>, 64>(device, input)
            } else {
                let mut output: Self::Output = HbmTensor::new();
                super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
                    .forward(device, (input, &mut output));
                output
            }
        } else {
            let mut output: Self::Output = HbmTensor::new();
            super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
                .forward(device, (input, &mut output));
            output
        }
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>)>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let live = count.extent::<m![R]>();
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        if const { super::rows::grouped::can_c0_shard::<In, Out, R, Tile>() } {
            if live <= 8 {
                weight.forward_w8a8_c0::<R, 8>(device, input)
            } else if live <= 16 {
                weight.forward_w8a8_c0::<R, 16>(device, input)
            } else if live <= 64 {
                weight.forward_w8a8_c0::<R, 64>(device, input)
            } else {
                self.forward(device, input)
            }
        } else {
            self.forward(device, input)
        }
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, H: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), R, In % ({ Symbol<H> })]>,
        &Value<Chips>,
    )> for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (
            &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), R, In % ({ Symbol<H> })]>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let live = count.extent::<m![R]>();
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        if const { super::rows::grouped::can_c0_shard::<In, Out, R, Tile>() } {
            if live <= 8 {
                weight.forward_w8a8_c0_grouped::<R, H, 8>(device, input)
            } else if live <= 16 {
                weight.forward_w8a8_c0_grouped::<R, H, 16>(device, input)
            } else if live <= 64 {
                weight.forward_w8a8_c0_grouped::<R, H, 64>(device, input)
            } else {
                self.forward(device, input)
            }
        } else {
            self.forward(device, input)
        }
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, H: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), R, In % ({ Symbol<H> })]>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), R, In % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &()).forward(
            device,
            (input, &mut super::rows::grouped::Output(&mut output)),
        );
        output
    }
}

#[derive(DeviceSend)]
pub struct C0Dp<L>(pub L);

#[derive(DeviceSend)]
pub struct C0DpBlocks<L>(pub L);

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for C0Dp<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_c0_dp(device, input, &mut output);
        output
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Time: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time>,
    )> for C0Dp<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, items): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time>,
        ),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        type Eight = crate::tensor::axis::Eight;
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output: HbmTensor<bf16, Chips, m![R, Out]> = HbmTensor::new();
        let live = items.rows().extent::<m![R]>();
        if const { R::SIZE > 8 && R::SIZE.is_multiple_of(8) } && live <= 8 {
            let src_pad: HbmTensor<bf16, Chips, m![Eight # R, In]> =
                unsafe { input.view().alias() };
            let slice: HbmTensor<bf16, Chips, m![Eight, In]> = unsafe { src_pad.view().alias() };
            let mut out8: HbmTensor<bf16, Chips, m![Eight, Out]> = HbmTensor::new();
            weight.forward_c0_dp_small(device, &slice, &mut out8);
            let dst = unsafe { output.view_mut().reshape::<Chips, m![Eight #{!} R, Out]>() };
            out8.view().to_hbm_view(&mut device.tdma, dst);
        } else {
            weight.forward_c0_dp(device, input, &mut output);
        }
        output
    }
}

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct SmallRows;

impl<'x, In: AxisName, Out: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, In]>,
        &SmallRows,
    )> for C0Dp<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            &'x HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, In]>,
            &SmallRows,
        ),
    ) -> Self::Output {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_c0_dp_small(device, input, &mut output);
        output
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for C0DpBlocks<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_c0_dp_blocks(device, input, &mut output);
        output
    }
}

impl<'x, 'o, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .forward(device, (input, &mut super::rows::grouped::Output(output)));
    }
}

impl<'x, In: AxisName, Out: AxisName, P: AxisName, Chips: M, W, S>
    Op<&'x Small<HbmTensor<bf16, Chips, m![P, In]>>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<DefaultTile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![P, Out]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, Chips, m![P, In]>>,
    ) -> Small<HbmTensor<bf16, Chips, m![P, Out]>> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_small(device, &input.0, &mut output);
        Small(output)
    }
}

impl<'x, In: AxisName, Out: AxisName, P: AxisName, Chips: M, W, S, A: AxisName, const N: usize>
    Op<&'x Small<HbmTensor<bf16, Chips, m![P, In]>>>
    for Linear<
        In,
        Out,
        Chips,
        fp8::Rows<m![In], m![Out], W, S, PackedTile<crate::ops::collective::Pieces<A, N>>>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, crate::ops::collective::Pieces<A, N>>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![P, Out]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, Chips, m![P, In]>>,
    ) -> Small<HbmTensor<bf16, Chips, m![P, Out]>> {
        Small(self.forward(device, &input.0))
    }
}

impl<'x, In: AxisName, Out: AxisName, P: AxisName, Chips: M, W, S, Format>
    Op<(
        &'x Small<HbmTensor<bf16, Chips, m![P, In]>>,
        core::marker::PhantomData<Small<()>>,
    )> for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, Format>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![P, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            &'x Small<HbmTensor<bf16, Chips, m![P, In]>>,
            core::marker::PhantomData<Small<()>>,
        ),
    ) -> HbmTensor<bf16, Chips, m![P, Out]> {
        self.forward_c0_single(device, &input.0)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x RowDm<bf16, R, In, Chips>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x RowDm<bf16, R, In, Chips>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &()).forward(
            device,
            (input, &mut super::rows::grouped::Output(&mut output)),
        );
        output
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = KeptDm<bf16, In, Out, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        weight.forward_kept_dm(device, input)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, W, S, Format>
    Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, Format>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    pub(crate) fn forward_c0_single<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, In]>,
    ) -> HbmTensor<bf16, Chips, m![P, Out]> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_c0_single(device, input, &mut output);
        output
    }

    pub(crate) fn forward_bf16_halves<R: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, In]>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        ),
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_bf16_halves(device, input, on_half_ready);
    }

    pub(crate) fn forward_quantized_halves<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, Chips>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_halves(device, input, on_half_ready)
    }

    pub(crate) fn forward_quantized_halves_split_cluster<SRow: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<Pieces<SRow, 2>, In, P, Chips>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_halves_split_cluster(device, input, on_half_ready)
    }

    pub(crate) fn forward_quantized_halves_split_block<SRow: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<Pieces<SRow, 2>, In, P, Chips>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
        HbmTensor<bf16, Chips, m![SRow, { Symbol<crate::tensor::parallel::Part<Out, 2>> }]>,
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_quantized_halves_split_block(device, input, on_half_ready)
    }

    pub(crate) fn forward_quantized_pair<R: AxisName, const P: usize>(
        &self,
        second: &Self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, Chips>,
        on_half_ready: impl FnMut(&mut Device, usize, &HbmTensor<bf16, Chips, m![R, Out]>),
    ) {
        let first = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let other = super::rows::grouped::PackedFp8 {
            codes: second.affine.weight.0.borrow(),
            scales: second.affine.weight.1.borrow(),
        };
        first.forward_quantized_pair(&other, device, input, on_half_ready);
    }
}

impl<In: AxisName, Out: AxisName, W, S, Format>
    Linear<In, Out, m![{ Symbol<Shard<2>> }], fp8::Rows<m![In], m![Out], W, S, Format>>
where
    W: Borrow<HbmTensor<f8e4m3, m![{ Symbol<Shard<2>> }], Packets<In, Out>>>,
    S: Borrow<HbmTensor<f32, m![{ Symbol<Shard<2>> }], m![Out]>>,
{
    pub(crate) fn forward_gathered<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, m![{ Symbol<Shard<2>> }]>,
        output: &mut HbmTensor<bf16, m![{ Symbol<Shard<2>> }], m![{ Symbol<Pieces<R, 2>> }, Out]>,
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_gathered(device, input, output);
    }

    pub(crate) fn forward_gathered_kept_dm<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &QuantizedRows<R, In, P, m![{ Symbol<Shard<2>> }]>,
    ) -> KeptDm<bf16, In, Out, Pieces<R, 2>, m![{ Symbol<Shard<2>> }]> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_gathered_kept_dm(device, input)
    }

    pub(crate) fn forward_small_kept_dm<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, m![{ Symbol<Shard<2>> }], m![P, In]>,
    ) -> super::rows::grouped::SmallDpKept<In, Out, P, m![{ Symbol<Shard<2>> }]> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_small_kept_dm(device, input)
    }

    pub(crate) fn forward_small_broadcast<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, m![{ Symbol<Shard<2>> }], m![P, In]>,
    ) -> HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, Out]> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_small_broadcast(device, input)
    }

    pub(crate) fn forward_small_from_dm<P: AxisName>(
        &self,
        device: &mut Device,
        load_in_dm: impl FnOnce(
            &mut Device,
            &mut super::rows::grouped::SmallDpInDm<In, Out, P, m![{ Symbol<Shard<2>> }]>,
        ),
        output: &mut HbmTensor<bf16, m![{ Symbol<Shard<2>> }], m![P, Out]>,
    ) {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_small_from_dm(device, load_in_dm, output);
    }

    pub(crate) fn forward_small_broadcast_from_dm<P: AxisName>(
        &self,
        device: &mut Device,
        load_in_dm: impl FnOnce(
            &mut Device,
            &mut super::rows::grouped::SmallDpInDm<In, Out, P, m![{ Symbol<Shard<2>> }]>,
        ),
    ) -> HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, Out]> {
        let weight = super::rows::grouped::PackedFp8 {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        weight.forward_small_broadcast_from_dm(device, load_in_dm)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<(&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>)>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = KeptDm<bf16, In, Out, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x HbmTensor<bf16, Chips, m![R, In]>, &Value<Chips>),
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let live = count.extent::<m![R]>();
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        if const { super::rows::grouped::can_c0_shard::<In, Out, R, Tile>() } {
            if live <= 8 {
                weight.forward_w8a8_c0_into_kept_dm::<R, 8>(device, input)
            } else if live <= 16 {
                weight.forward_w8a8_c0_into_kept_dm::<R, 16>(device, input)
            } else if live <= 64 {
                weight.forward_w8a8_c0_into_kept_dm::<R, 64>(device, input)
            } else {
                weight.forward_kept_dm(device, input)
            }
        } else {
            weight.forward_kept_dm(device, input)
        }
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    Op<&'x QuantizedRows<R, In, P, Chips>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<R, In, P, Chips>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_quantized(device, input, &mut output);
        output
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    Op<(&'x QuantizedRows<R, In, P, Chips>, &Value<Chips>)>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x QuantizedRows<R, In, P, Chips>, &Value<Chips>),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_quantized_live(device, input, count, &mut output);
        output
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    Op<&'x QuantizedRows<R, In, P, Chips>>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = KeptDm<bf16, In, Out, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<R, In, P, Chips>,
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        weight.forward_quantized_kept_dm(device, input)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    Op<(&'x QuantizedRows<R, In, P, Chips>, &Value<Chips>)>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = KeptDm<bf16, In, Out, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x QuantizedRows<R, In, P, Chips>, &Value<Chips>),
    ) -> KeptDm<bf16, In, Out, R, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        weight.forward_quantized_kept_dm_live(device, input, count)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    Op<&'x RowDm<bf16, R, In, Chips>>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = RowDm<bf16, R, Out, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x RowDm<bf16, R, In, Chips>,
    ) -> RowDm<bf16, R, Out, Chips> {
        let weight = super::rows::grouped::PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output: RowDm<bf16, R, Out, Chips> = DmTensor::new();
        super::rows::Projection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .forward(device, (input, &mut output));
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::tensor::axis::Rows;
    use crate::tensor::form::Weight;
    use crate::tensor::form::grouped::pack;

    mod feed_forward {
        //! Checked prefix composition of grouped gate/up, HBM SwiGLU and grouped down projections.

        use crate::Op;
        use crate::load::{Checkpoint, Context, Load};
        use crate::ops::attention::geometry::Hidden;
        use crate::ops::linear::Linear;
        use crate::ops::pointwise::SwiGlu;
        use crate::ops::swiglu::{GateUp, Intermediate};
        use crate::tensor::form::grouped::{Grouped, Layout};
        use crate::tensor::{axis::Rows, live::BlockPrefix, scalar::Value};
        use crate::tests::DEVICE;
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::launch;

        type R = Rows<10496>;
        type B = Rows<256>;
        type H = Hidden<128>;
        type I = Intermediate<2048>;
        type Input<N = R> = HbmTensor<bf16, m![1], m![{ Symbol<N> }, H]>;
        type Packed<N = R> = HbmTensor<bf16, m![1], m![{ Symbol<N> }, { Symbol<GateUp<I>> }]>;
        type Product<N = R> = HbmTensor<bf16, m![1], m![{ Symbol<N> }, I]>;
        type Scratch<N = R> = (Packed<N>, Product<N>, Input<N>);

        #[derive(DeviceSend, Load)]
        struct Weights<U, D> {
            fc1: U,
            fc2: D,
        }

        type Owned = Weights<
            Linear<H, GateUp<I>, m![1], Grouped<H, GateUp<I>>>,
            Linear<I, H, m![1], Grouped<I, H>>,
        >;
        type Borrowed<'a> = Weights<
            Linear<
                H,
                GateUp<I>,
                m![1],
                Grouped<H, GateUp<I>, m![1], &'a HbmTensor<bf16, m![1], Layout<H, GateUp<I>>>>,
            >,
            Linear<I, H, m![1], Grouped<I, H, m![1], &'a HbmTensor<bf16, m![1], Layout<I, H>>>>,
        >;

        const PERIOD: usize = 29;
        const POISON: u16 = 0x7fc1;
        const SENTINELS: [f32; 3] = [13.0, 17.0, 19.0];

        struct Reference {
            packed: Vec<bf16>,
            product: Vec<bf16>,
            output: Vec<bf16>,
        }

        impl Reference {
            fn new() -> Self {
                let mut result = Self {
                    packed: Vec::new(),
                    product: Vec::new(),
                    output: Vec::new(),
                };
                let mut differing_rounds = 0;
                for row in 0..PERIOD {
                    let projected: Vec<_> = (0..2 * I::SIZE)
                        .map(|column| {
                            rounded(
                                (0..H::SIZE)
                                    .map(|k| {
                                        f64::from(value(row, k).to_f32())
                                            * f64::from(up(column, k).to_f32())
                                    })
                                    .sum(),
                            )
                        })
                        .collect();
                    let products: Vec<_> = (0..I::SIZE)
                        .map(|k| {
                            let gate = f64::from(projected[k].to_f32());
                            let up = f64::from(projected[I::SIZE + k].to_f32());
                            let silu = gate / (1.0 + (-gate).exp());
                            let twice = rounded(f64::from(rounded(silu).to_f32()) * up);
                            differing_rounds +=
                                usize::from(twice.to_bits() != rounded(silu * up).to_bits());
                            twice
                        })
                        .collect();
                    for column in 0..H::SIZE {
                        result.output.push(rounded(
                            (0..I::SIZE)
                                .map(|k| {
                                    f64::from(products[k].to_f32())
                                        * f64::from(down(column, k).to_f32())
                                })
                                .sum(),
                        ));
                    }
                    result.packed.extend(projected);
                    result.product.extend(products);
                }
                assert!(
                    differing_rounds > 100,
                    "fixture must distinguish the two rounding boundaries"
                );
                result
            }
        }

        #[device(chip = 1)]
        fn into(
            device: &mut Device,
            weights: &Borrowed<'_>,
            input: &Input,
            count: &Value<m![1]>,
            scratch: &mut Scratch,
        ) {
            let prefix = BlockPrefix::<(), R, B>::read(count);
            weights
                .fc1
                .forward(&mut *device, (&prefix.with(input), &mut scratch.0));
            SwiGlu.forward(&mut *device, (&prefix.with(&scratch.0), &mut scratch.1));
            weights
                .fc2
                .forward(device, (&prefix.with(&scratch.1), &mut scratch.2));
        }

        fn value(row: usize, column: usize) -> bf16 {
            if row.is_multiple_of(PERIOD) {
                bf16::from_f32(0.0)
            } else {
                bf16::from_f32(((row * 11 + column * 5) % PERIOD) as f32 / 4.0 - 14.0 / 4.0)
            }
        }

        fn up(column: usize, k: usize) -> bf16 {
            let feature = column % I::SIZE;
            let channel = if column < I::SIZE {
                feature % H::SIZE
            } else {
                (feature * 7 + 1) % H::SIZE
            };
            bf16::from_f32(if k == channel { 1.0 } else { 0.0 })
        }

        fn down(column: usize, k: usize) -> bf16 {
            bf16::from_f32(((column * 11 + k * 7) % 31) as f32 / 64.0 - 15.0 / 64.0)
        }

        fn rounded(x: f64) -> bf16 {
            bf16::from_f32(x as f32)
        }

        fn checkpoint() -> (tempfile::TempDir, Checkpoint) {
            let directory = tempfile::tempdir().unwrap();
            let up: Vec<_> = (0..2 * I::SIZE * H::SIZE)
                .map(|at| up(at / H::SIZE, at % H::SIZE))
                .collect();
            let down: Vec<_> = (0..H::SIZE * I::SIZE)
                .map(|at| down(at / I::SIZE, at % I::SIZE))
                .collect();
            let up = bf16::to_buf(&up);
            let down = bf16::to_buf(&down);
            let views = [
                (
                    "fc1.weight",
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::BF16,
                        vec![2 * I::SIZE, H::SIZE],
                        &up,
                    )
                    .unwrap(),
                ),
                (
                    "fc2.weight",
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::BF16,
                        vec![H::SIZE, I::SIZE],
                        &down,
                    )
                    .unwrap(),
                ),
            ];
            safetensors::serialize_to_file(
                views,
                &None,
                &directory.path().join("weights.safetensors"),
            )
            .unwrap();
            let source = Checkpoint::new(directory.path(), Some(serde_json::json!({}))).unwrap();
            (directory, source)
        }

        async fn scratch<N: AxisName>(device: &mut Device) -> Scratch<N> {
            (
                HostTensor::<bf16, m![{ Symbol<N> }, { Symbol<GateUp<I>> }]>::from_vec(
                    std::iter::repeat_n(bf16::from_f32(SENTINELS[0]), N::SIZE * 2 * I::SIZE),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                HostTensor::<bf16, m![{ Symbol<N> },I]>::from_vec(std::iter::repeat_n(
                    bf16::from_f32(SENTINELS[1]),
                    N::SIZE * I::SIZE,
                ))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                HostTensor::<bf16, m![{ Symbol<N> },H]>::from_vec(std::iter::repeat_n(
                    bf16::from_f32(SENTINELS[2]),
                    N::SIZE * H::SIZE,
                ))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            )
        }

        fn check(
            values: &[bf16],
            rows: usize,
            width: usize,
            oracle: &[bf16],
            sentinel: f32,
            exact: bool,
        ) {
            assert_eq!(values.len(), R::SIZE * width);
            for row in 0..R::SIZE {
                for column in 0..width {
                    let got = values[row * width + column];
                    if row >= rows {
                        assert_eq!(
                            got.to_bits(),
                            bf16::from_f32(sentinel).to_bits(),
                            "tail row {row} column {column}"
                        );
                    } else {
                        let want = oracle[(row % PERIOD) * width + column];
                        if exact || row.is_multiple_of(PERIOD) {
                            assert_eq!(got.to_bits(), want.to_bits(), "row {row} column {column}");
                        } else {
                            let (got, want) = (f64::from(got.to_f32()), f64::from(want.to_f32()));
                            assert!(
                                got.is_finite() && (got - want).abs() <= want.abs() / 128.0 + 1e-3,
                                "row {row} column {column}: {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }

        #[tokio::test(flavor = "current_thread")]
        async fn checked_ffn_prefixes_preserve_rounding_values_zero_rows_and_tails() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let (_directory, source) = checkpoint();
            let weights: Owned = source.load(&mut device).unwrap();
            let borrowed = Borrowed::load(&mut Context::new(None), &weights).unwrap();
            let reference = Reference::new();
            for blocks in [0, 1, 2, 3, 37, 38, 39, 41, 1, 0] {
                let rows = blocks * B::SIZE;
                let prefix = BlockPrefix::<(), R, B>::try_over(rows).unwrap();
                let count = HostTensor::<i32, m![1]>::from_vec([prefix.blocks() as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let input: Input =
                    HostTensor::<bf16, m![R, H]>::from_vec((0..R::SIZE * H::SIZE).map(|at| {
                        if at / H::SIZE < rows {
                            value(at / H::SIZE, at % H::SIZE)
                        } else {
                            bf16::from_bits(POISON)
                        }
                    }))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let mut active = scratch::<R>(&mut device).await;
                launch(into, (&mut device, &borrowed, &input, &count, &mut active))
                    .await
                    .unwrap();
                let packed = active
                    .0
                    .to_host::<m![R,{ Symbol<GateUp<I>> }]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let product = active
                    .1
                    .to_host::<m![R, I]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let output = active
                    .2
                    .to_host::<m![R, H]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                check(
                    &packed,
                    rows,
                    2 * I::SIZE,
                    &reference.packed,
                    SENTINELS[0],
                    true,
                );
                check(
                    &product,
                    rows,
                    I::SIZE,
                    &reference.product,
                    SENTINELS[1],
                    false,
                );
                // The final accumulation can amplify near-tie SiLU rounding, so use the existing
                // public MLP's 1% relative-L2 criterion, retaining exact zeros and strict tail bits.
                let (mut error, mut norm) = (0.0f64, 0.0f64);
                for row in 0..R::SIZE {
                    for column in 0..H::SIZE {
                        let got = output[row * H::SIZE + column];
                        if row >= rows {
                            assert_eq!(got.to_bits(), bf16::from_f32(SENTINELS[2]).to_bits());
                        } else {
                            let want = reference.output[(row % PERIOD) * H::SIZE + column];
                            assert!(got.to_f32().is_finite());
                            if row.is_multiple_of(PERIOD) {
                                assert_eq!(got.to_bits(), 0);
                            }
                            error += (f64::from(got.to_f32()) - f64::from(want.to_f32())).powi(2);
                            norm += f64::from(want.to_f32()).powi(2);
                        }
                    }
                }
                if norm > 0.0 {
                    assert!(
                        (error / norm).sqrt() < 1e-2,
                        "work {rows}, relative L2 {}",
                        (error / norm).sqrt()
                    );
                }
            }
        }
    }

    type In = Hidden<128>;
    type Out = ProjectionWidth<2048>;
    type R = Rows<768>;

    #[device(chip = 1)]
    fn project(
        device: &mut Device,
        grouped: &Linear<In, Out, m![1], Grouped<In, Out>>,
        input: &HbmTensor<bf16, m![1], m![R, In]>,
    ) -> HbmTensor<bf16, m![1], m![R, Out]> {
        grouped.forward(device, input)
    }

    /// Exact dyadic inputs make every FP32 sum exact, leaving only BF16 rounding.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_against_fp64_dot_products() {
        use furiosa_opt_std::runtime::launch;

        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(project.topology());
        type In = Hidden<128>;
        type Out = ProjectionWidth<2048>;
        type R = Rows<768>;
        let weight: Vec<bf16> = (0..In::SIZE * Out::SIZE)
            .map(|i| bf16::from_f32(((i * 17 % 63) as f32 - 31.0) / 32.0))
            .collect();
        let rows: Vec<bf16> = (0..R::SIZE * In::SIZE)
            .map(|i| bf16::from_f32(((i * 23 % 61) as f32 - 30.0) / 32.0))
            .collect();
        let packed = pack::<In, Out, m![1]>(HostTensor::from_vec(weight.clone()));
        let grouped = Linear::new(Weight::new(Grouped::new(Weight::new(
            packed
                .to_hbm::<m![1], Layout<In, Out>>(&mut device.pdma)
                .await
                .unwrap(),
        ))));
        let input = HostTensor::<bf16, m![R, In]>::from_vec(rows.clone())
            .to_hbm::<m![1], m![R, In]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project, (&mut device, &grouped, &input))
            .await
            .unwrap()
            .to_host::<m![R, Out]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in [0, 255, 256, 511, 512, 767] {
            for column in 0..Out::SIZE {
                let expected: f64 = rows[row * In::SIZE..][..In::SIZE]
                    .iter()
                    .zip(&weight[column * In::SIZE..][..In::SIZE])
                    .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                    .sum();
                assert_eq!(
                    output[row * Out::SIZE + column].to_bits(),
                    bf16::from_f32(expected as f32).to_bits(),
                    "row {row}, column {column}"
                );
            }
        }
    }
}

#[cfg(test)]
mod update_tests {
    use super::{Grouped, Layout, Linear};
    use crate::load::{Checkpoint, Context, Failed, Load, LoadError, Update};
    use crate::tensor::memory::residency::{Path, Residency, Visit};
    use crate::tensor::memory::{Hbm, Memory};
    use furiosa_opt_std::prelude::*;
    use safetensors::Dtype;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    axes![In = 128, Out = 512];
    type Chips = m![1];

    struct Storage;
    struct Values {
        data: Mutex<Vec<bf16>>,
        writes: AtomicUsize,
    }
    #[derive(Clone)]
    struct Leaf(Arc<Values>);

    impl Memory for Storage {
        type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Leaf;
    }

    impl<E: M> Load<HostTensor<bf16, E>> for Leaf {
        fn load(cx: &mut Context<'_>, host: HostTensor<bf16, E>) -> Result<Self, LoadError> {
            cx.share(
                |_| {
                    Ok(Self(Arc::new(Values {
                        data: Mutex::new(host.into_vec()),
                        writes: AtomicUsize::new(0),
                    })))
                },
                |_, leaf| Ok((leaf.clone(), leaf)),
            )
        }
    }

    /// The existing allocation is observed through every alias, just as a device leaf's is.
    impl<'t, E: M> Load<(&'t mut Leaf, HostTensor<bf16, E>)> for &'t mut Leaf {
        fn load(
            _: &mut Context<'_>,
            (into, host): (&'t mut Leaf, HostTensor<bf16, E>),
        ) -> Result<Self, LoadError> {
            let values = host.into_vec();
            into.0.data.lock().unwrap().copy_from_slice(&values);
            into.0.writes.fetch_add(1, Ordering::Relaxed);
            Ok(into)
        }
    }

    type Projection<X> = Linear<
        In,
        Out,
        Chips,
        Grouped<In, Out, Chips, <X as Memory>::Tensor<bf16, Chips, Layout<In, Out>>>,
    >;

    #[derive(Load, Residency)]
    #[residency(memory(X))]
    struct Tied<X: Memory> {
        target: Projection<X>,
        #[load(tied = "target")]
        tied: Projection<X>,
    }

    #[derive(Default)]
    struct Observe(Vec<Arc<Values>>);
    impl Visit<Storage> for Observe {
        type Error = std::convert::Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &Leaf,
            _: Path<'_>,
        ) -> Result<(), Self::Error> {
            self.0.push(leaf.0.clone());
            Ok(())
        }
    }

    fn chunk(tensors: &[(&str, f32)]) -> Checkpoint {
        let mut source = Checkpoint::default();
        for &(name, value) in tensors {
            source
                .insert(
                    name,
                    Dtype::BF16,
                    &[Out::SIZE, In::SIZE],
                    bf16::from_f32(value)
                        .to_bits()
                        .to_le_bytes()
                        .repeat(Out::SIZE * In::SIZE),
                )
                .unwrap();
        }
        source
    }

    fn loaded<'a>(
        result: Result<Update<'a, Tied<Storage>>, Failed<'a, Tied<Storage>>>,
    ) -> Update<'a, Tied<Storage>> {
        match result {
            Ok(update) => update,
            Err(Failed::Refused(_, error) | Failed::Poisoned(error)) => panic!("{error}"),
        }
    }

    /// Checkpoint updates retain the existing shared allocation, consume matching tied copies,
    /// wait for a missing target, and refuse malformed data before the affected write.
    #[test]
    fn strict_updates_compare_tied_copies_and_keep_existing_storage() {
        let mut tree =
            Tied::<Storage>::load(&mut Context::new(None), &chunk(&[("target.weight", 1.0)]))
                .unwrap();
        let mut seen = Observe::default();
        Tied::<Hbm>::visit(&tree, &mut seen, Path::ROOT).unwrap();
        assert!(Arc::ptr_eq(&seen.0[0], &seen.0[1]));
        let existing = seen.0[0].clone();
        let assert_value = |expected: f32| {
            assert!(
                existing
                    .data
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|&value| value == bf16::from_f32(expected))
            );
        };
        loaded(
            Update::<Tied<Storage>>::new(&mut tree, None)
                .load(&chunk(&[("target.weight", 2.0), ("tied.weight", 2.0)])),
        )
        .finish()
        .unwrap();
        assert_value(2.0);
        let mut after = Observe::default();
        Tied::<Hbm>::visit(&tree, &mut after, Path::ROOT).unwrap();
        assert!(after.0.iter().all(|owner| Arc::ptr_eq(owner, &existing)));

        let before = existing.writes.load(Ordering::Relaxed);
        let update = loaded(
            Update::<Tied<Storage>>::new(&mut tree, None).load(&chunk(&[("tied.weight", 3.0)])),
        );
        assert_eq!(existing.writes.load(Ordering::Relaxed), before);
        assert_value(2.0);
        loaded(update.load(&chunk(&[("target.weight", 3.0)])))
            .finish()
            .unwrap();
        assert_value(3.0);

        for (dtype, shape, reason) in [
            (
                Dtype::BF16,
                [Out::SIZE / 2, In::SIZE * 2],
                "shape [256, 256], the leaf holds [512, 128]",
            ),
            (
                Dtype::I32,
                [Out::SIZE, In::SIZE],
                "stored as I32, the leaf holds BF16",
            ),
        ] {
            let mut invalid = Checkpoint::default();
            invalid
                .insert(
                    "target.weight",
                    dtype,
                    &shape,
                    vec![0; shape.iter().product::<usize>() * dtype.size()],
                )
                .unwrap();
            let before = existing.writes.load(Ordering::Relaxed);
            match Update::<Tied<Storage>>::new(&mut tree, None).load(&invalid) {
                Err(Failed::Refused(
                    _,
                    LoadError::InvalidData {
                        name,
                        reason: actual,
                    },
                )) => {
                    assert_eq!(name, "target.weight");
                    assert_eq!(actual, reason);
                }
                Err(Failed::Refused(_, error) | Failed::Poisoned(error)) => panic!("{error}"),
                Ok(_) => panic!("malformed data must not update the existing projection"),
            }
            assert_eq!(existing.writes.load(Ordering::Relaxed), before);
            assert_value(3.0);
        }

        let before = existing.writes.load(Ordering::Relaxed);
        match Update::<Tied<Storage>>::new(&mut tree, None)
            .load(&chunk(&[("target.weight", 3.0), ("tied.weight", 4.0)]))
        {
            Err(Failed::Refused(_, LoadError::InvalidData { name, reason })) => {
                assert_eq!(name, "tied.weight");
                assert_eq!(reason, "tied copy differs from target.weight");
            }
            Err(Failed::Refused(_, error) | Failed::Poisoned(error)) => panic!("{error}"),
            Ok(_) => panic!("a conflicting stored tie must be refused"),
        }
        assert_eq!(
            existing.writes.load(Ordering::Relaxed),
            before + 1,
            "the valid target may write before the conflicting tied rule refuses"
        );
        assert_value(3.0);
    }
}

#[cfg(test)]
mod prefix_tests {
    //! Checked runtime prefixes across strict loading, borrowed storage and public grouped Ops.

    use crate::Op;
    use crate::load::{Checkpoint, Context, Load};
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::ops::linear::Linear;
    use crate::tensor::axis::Rows;
    use crate::tensor::form::Weight;
    use crate::tensor::form::grouped::{Grouped, Layout};
    use crate::tensor::live::{BlockPrefix, Live, Small};
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    type R = Rows<2048>;
    type B = Rows<256>;
    type In = Hidden<128>;
    type Out = ProjectionWidth<2048>;
    type Input = HbmTensor<bf16, m![1], m![R, In]>;
    type Output = HbmTensor<bf16, m![1], m![R, Out]>;
    type Owned = Linear<In, Out, m![1], Grouped<In, Out>>;
    type Borrowed<'a> = Linear<
        In,
        Out,
        m![1],
        Grouped<In, Out, m![1], &'a HbmTensor<bf16, m![1], Layout<In, Out>>>,
    >;

    type FullIn = Hidden<5376>;
    type FullOut = ProjectionWidth<28672>;
    type FullRows = Rows<10496>;
    type FullInput = HbmTensor<bf16, m![1], m![FullRows, FullIn]>;
    type FullOutput = HbmTensor<bf16, m![1], m![FullRows, FullOut]>;
    type FullProjection = Linear<FullIn, FullOut, m![1], Grouped<FullIn, FullOut>>;

    const SENTINEL: f32 = 13.0;
    const POISON: u16 = 0x7fc1;
    const INPUT_PERIOD: usize = 29;
    const OUTPUT_PERIOD: usize = 31;

    #[device(chip = 1)]
    fn into(
        device: &mut Device,
        module: &Borrowed<'_>,
        input: &Input,
        blocks: &Value<m![1]>,
        output: &mut Output,
    ) {
        let prefix = BlockPrefix::<(), R, B>::read(blocks).with(input);
        let _: Live<(), R> = module.forward(device, (&prefix, output));
    }

    #[device(chip = 1)]
    fn owned(device: &mut Device, module: &Owned, input: &Input, blocks: &Value<m![1]>) -> Output {
        let prefix = BlockPrefix::<(), R, B>::read(blocks).with(input);
        let result: Live<Output, R> = module.forward(device, &prefix);
        result.into_value()
    }

    #[device(chip = 1)]
    fn full_prefix(
        device: &mut Device,
        module: &FullProjection,
        input: &FullInput,
        blocks: &Value<m![1]>,
        output: &mut FullOutput,
    ) {
        let prefix = BlockPrefix::<(), FullRows, B>::read(blocks).with(input);
        module.forward(device, (&prefix, output));
    }

    #[device(chip = 1)]
    fn full_fixed(device: &mut Device, module: &FullProjection, input: &FullInput) -> FullOutput {
        module.forward(device, input)
    }

    fn coefficient(column: usize, k: usize) -> bf16 {
        bf16::from_f32(((column * 17 + k * 3) % OUTPUT_PERIOD) as f32 / 16.0 - 15.0 / 16.0)
    }

    fn input(row: usize, k: usize) -> bf16 {
        bf16::from_f32(((row * 11 + k * 5) % INPUT_PERIOD) as f32 / 16.0 - 14.0 / 16.0)
    }

    /// Compute independent FP64 dot products for every distinct row/column class. Periods coprime
    /// to the tile and pass widths keep permutation mistakes observable without repeating the same
    /// FP64 dot millions of times. Dyadic products and these small sums are exactly representable
    /// in FP32, so the final BF16 bits are the complete numerical oracle.
    fn reference() -> Vec<bf16> {
        (0..INPUT_PERIOD * OUTPUT_PERIOD)
            .map(|index| {
                let (row, column) = (index / OUTPUT_PERIOD, index % OUTPUT_PERIOD);
                let dot = (0..In::SIZE)
                    .map(|k| {
                        f64::from(input(row, k).to_f32())
                            * f64::from(coefficient(column, k).to_f32())
                    })
                    .sum::<f64>();
                bf16::from_f32(dot as f32)
            })
            .collect()
    }

    fn check(values: &[bf16], rows: usize, tail: bool, reference: &[bf16]) {
        let allocated = if tail { R::SIZE } else { rows };
        assert_eq!(values.len(), allocated * Out::SIZE);
        for row in 0..allocated {
            for column in 0..Out::SIZE {
                let expected = if row < rows {
                    reference[(row % INPUT_PERIOD) * OUTPUT_PERIOD + column % OUTPUT_PERIOD]
                } else {
                    bf16::from_f32(SENTINEL)
                };
                assert_eq!(
                    values[row * Out::SIZE + column].to_bits(),
                    expected.to_bits(),
                    "row {row}, column {column}, work {rows}"
                );
            }
        }
    }

    fn checkpoint() -> (tempfile::TempDir, Checkpoint) {
        let directory = tempfile::tempdir().unwrap();
        let values: Vec<_> = (0..Out::SIZE * In::SIZE)
            .map(|at| coefficient(at / In::SIZE, at % In::SIZE))
            .collect();
        let bytes = bf16::to_buf(&values);
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::BF16,
            vec![Out::SIZE, In::SIZE],
            &bytes,
        )
        .unwrap();
        safetensors::serialize_to_file(
            [("weight", view)],
            &None,
            &directory.path().join("weights.safetensors"),
        )
        .unwrap();
        let source = Checkpoint::new(directory.path(), Some(serde_json::json!({}))).unwrap();
        (directory, source)
    }

    /// Refuse invalid work before preparing transport or launching a projection.
    #[test]
    fn grouped_work_refuses_unaligned_or_oversized_prefixes() {
        for rows in [1, 255, 257, R::SIZE + B::SIZE] {
            assert!(
                BlockPrefix::<(), R, B>::try_over(rows).is_none(),
                "rows {rows}"
            );
        }
        for rows in [0, B::SIZE, R::SIZE] {
            let prefix = BlockPrefix::<(), R, B>::try_over(rows).unwrap();
            assert_eq!(prefix.blocks() * B::SIZE, rows);
        }
    }

    /// Check a 5376 -> 28672 runtime prefix against the static grouped projection.
    /// Empty, odd and even work also preserve destination tails.
    #[tokio::test(flavor = "current_thread")]
    async fn full_width_prefix_matches_the_static_grouped_projection() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let canonical = Tensor::<bf16, m![FullOut, FullIn]>::from_vec(
            (0..FullOut::SIZE * FullIn::SIZE)
                .map(|at| coefficient(at / FullIn::SIZE, at % FullIn::SIZE)),
        );
        let packed = canonical
            .transpose::<Layout<FullIn, FullOut>>(false)
            .into_vec();
        let weight = Grouped::new(Weight::new(
            HostTensor::<bf16, Layout<FullIn, FullOut>>::from_vec(packed)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let model = FullProjection::new(Weight::new(weight));
        for rows in [0, 256, 512, 9472, 9728, 9984] {
            let source: FullInput = HostTensor::<bf16, m![FullRows, FullIn]>::from_vec(
                (0..FullRows::SIZE * FullIn::SIZE).map(|at| {
                    if at / FullIn::SIZE < rows {
                        input(at / FullIn::SIZE, at % FullIn::SIZE)
                    } else {
                        bf16::from_bits(POISON)
                    }
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let count: Value<m![1]> = HostTensor::<i32, m![1]>::from_vec([rows as i32 / 256])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut destination: FullOutput = HostTensor::<bf16, m![FullRows, FullOut]>::from_vec(
                std::iter::repeat_n(bf16::from_f32(SENTINEL), FullRows::SIZE * FullOut::SIZE),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            launch(
                full_prefix,
                (&mut device, &model, &source, &count, &mut destination),
            )
            .await
            .unwrap();
            let actual = destination
                .to_host::<m![FullRows, FullOut]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            if rows > 0 {
                let expected = launch(full_fixed, (&mut device, &model, &source))
                    .await
                    .unwrap()
                    .to_host::<m![FullRows, FullOut]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                for at in 0..rows * FullOut::SIZE {
                    assert_eq!(
                        actual[at].to_bits(),
                        expected[at].to_bits(),
                        "work {rows}, element {at}"
                    );
                }
            }
            assert!(
                actual[rows * FullOut::SIZE..]
                    .iter()
                    .all(|value| value.to_bits() == bf16::from_f32(SENTINEL).to_bits()),
                "work {rows}: allocation tail changed"
            );
        }
    }

    /// One compiled entry handles empty, single, paired, odd/even and full work. Source NaNs past
    /// each prefix expose padded computation, and reused destination sentinels detect stray stores.
    /// The empty and short cases also exercise prefetch bounds. Owned and borrowed
    /// projections, in both public output forms, match independent FP64 dots.
    #[tokio::test(flavor = "current_thread")]
    async fn loaded_grouped_prefixes_match_fp64_and_preserve_allocation_tails() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let (_directory, source) = checkpoint();
        let module: Owned = source.load(&mut device).unwrap();
        let borrowed = Borrowed::load(&mut Context::new(None), &module).unwrap();
        let reference = reference();
        let sentinel = || {
            HostTensor::<bf16, m![R, Out]>::from_vec(std::iter::repeat_n(
                bf16::from_f32(SENTINEL),
                R::SIZE * Out::SIZE,
            ))
        };
        let mut destination: Output = sentinel().to_hbm(&mut device.pdma).await.unwrap();
        for blocks in [0, 1, 2, 3, 4, 7, 8, 1, 0] {
            let rows = blocks * B::SIZE;
            let prefix = BlockPrefix::<(), R, B>::try_over(rows).unwrap();
            let count = HostTensor::<i32, m![1]>::from_vec([prefix.blocks() as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let values: Input =
                HostTensor::<bf16, m![R, In]>::from_vec((0..R::SIZE * In::SIZE).map(|at| {
                    if at / In::SIZE < rows {
                        input(at / In::SIZE, at % In::SIZE)
                    } else {
                        bf16::from_bits(POISON)
                    }
                }))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            sentinel()
                .to_hbm(&mut device.pdma)
                .output(&mut destination)
                .await
                .unwrap();
            launch(
                into,
                (&mut device, &borrowed, &values, &count, &mut destination),
            )
            .await
            .unwrap();
            let got = destination
                .to_host::<m![R, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            check(&got, rows, true, &reference);
            let result = launch(owned, (&mut device, &module, &values, &count))
                .await
                .unwrap();
            if rows > 0 {
                let bytes = result
                    .into_buffer()
                    .slice(.., ..rows * Out::SIZE * 2)
                    .unwrap()
                    .to_host(&mut device.pdma)
                    .await
                    .unwrap();
                let got: Vec<_> = bytes
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                check(&got, rows, false, &reference);
            }
        }
    }
}
