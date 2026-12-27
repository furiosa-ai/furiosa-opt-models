//! A block's running peak and unnormalized products across spans.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Holds a block's peaks as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PeakOperand;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName> Module<&Peak<Chips, KvHeads, Groups>>
    for PeakOperand
{
    type Output = Top<Chips, KvHeads, Groups>;

    fn forward(&self, device: &mut Device, peak: &Peak<Chips, KvHeads, Groups>) -> Self::Output {
        device
        .sub
        .begin(peak.view())
        .fetch::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .collect::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .to_vrf()
    }
}

/// Holds the running peaks of block `.1` as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HeldPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(&Peaks<Chips, QAxis, KvHeads, Groups>, usize)> for HeldPeak
{
    type Output = Top<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peaks, block): (&Peaks<Chips, QAxis, KvHeads, Groups>, usize),
    ) -> Self::Output {
        device
        .sub
        .begin(peaks.view().tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block))
        .fetch::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .collect::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .to_vrf()
    }
}

/// Keeps a block's peaks as its running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(
        &Peak<Chips, KvHeads, Groups>,
        &mut Peaks<Chips, QAxis, KvHeads, Groups>,
        usize,
    )> for KeepPeak
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (peak, peaks, block): (
            &Peak<Chips, KvHeads, Groups>,
            &mut Peaks<Chips, QAxis, KvHeads, Groups>,
            usize,
        ),
    ) -> Self::Output {
        device
        .main
        .begin(peak.view())
        .fetch::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .collect::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit_view(
            peaks
                .view_mut()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeakSlot<QAxis, KvHeads, Groups>>(block),
        );
    }
}
/// Raises a block's peaks to at least the running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RaisePeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(&Peak<Chips, KvHeads, Groups>, &Top<Chips, KvHeads, Groups>)> for RaisePeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peak, held): (&Peak<Chips, KvHeads, Groups>, &Top<Chips, KvHeads, Groups>),
    ) -> Self::Output {
        device
        .main
        .begin(peak.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, held)
        .vector_final()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit()
    }
}

/// Factor `exp(running - raised)` of what block `.1` summed so far.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecayPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(
        &Peaks<Chips, QAxis, KvHeads, Groups>,
        usize,
        &Top<Chips, KvHeads, Groups>,
    )> for DecayPeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peaks, block, top): (
            &Peaks<Chips, QAxis, KvHeads, Groups>,
            usize,
            &Top<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        device
        .main
        .begin(
            peaks
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
        )
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Q<KvHeads> } % 2, Groups / 2, Groups % 2],
            m![{ Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_fp_binary(FpBinaryOp::SubF, top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_final()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit()
    }
}

/// Holds a factor a row as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShareOperand;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName> Module<&Peak<Chips, KvHeads, Groups>>
    for ShareOperand
{
    type Output = Share<Chips, KvHeads, Groups>;

    fn forward(&self, device: &mut Device, kept: &Peak<Chips, KvHeads, Groups>) -> Self::Output {
        device
            .sub
            .begin(kept.view())
            .fetch::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
            .collect::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
            .to_vrf()
    }
}

/// Keeps a block's unnormalized products as its running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepProduct;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Product<Chips, KvHeads, Groups, Head>,
        &mut Products<Chips, QAxis, KvHeads, Groups, Head>,
        usize,
    )> for KeepProduct
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (product, products, block): (
            &Product<Chips, KvHeads, Groups, Head>,
            &mut Products<Chips, QAxis, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        device
        .main
        .begin(product.view())
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit_view(
            products
                .view_mut()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProductSlot<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        );
    }
}
/// Running products of block `.1`, times a factor a row.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecayProduct;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Products<Chips, QAxis, KvHeads, Groups, Head>,
        usize,
        &Share<Chips, KvHeads, Groups>,
    )> for DecayProduct
{
    type Output = Product<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (products, block, share): (
            &Products<Chips, QAxis, KvHeads, Groups, Head>,
            usize,
            &Share<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        device
        .main
        .begin(
            products
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProduct<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        )
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 4], m![{ C<Head> } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), share)
        .vector_widen_concat::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit()
    }
}

/// Sum of two products.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct AddProducts;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Product<Chips, KvHeads, Groups, Head>,
        &Product<Chips, KvHeads, Groups, Head>,
    )> for AddProducts
{
    type Output = Product<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (scaled, product): (
            &Product<Chips, KvHeads, Groups, Head>,
            &Product<Chips, KvHeads, Groups, Head>,
        ),
    ) -> Self::Output {
        device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(scaled.view(), product.view())
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, Summand, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, Summand, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Summand, m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit()
    }
}
