//! A block's running peak and unnormalized products across spans.

use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use furiosa_opt_std::prelude::*;

use super::*;

/// Holds the running peaks of block `.1` as a vector operand.
pub fn held_peak<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    peaks: &Peaks<Chips, QAxis, KvHeads, Groups>,
    block: usize,
) -> Top<Chips, KvHeads, Groups> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        peaks
            .view()
            .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
    )
}

/// Keeps a block's peaks as its running ones.
pub fn keep_peak<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    peaks: &mut Peaks<Chips, QAxis, KvHeads, Groups>,
    block: usize,
) {
    contramap::<
        DmTensor<_, _, _, _, m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        (
            peak.view(),
            peaks
                .view_mut()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeakSlot<QAxis, KvHeads, Groups>>(block),
        ),
    );
}

/// Raises a block's peaks to at least the running ones.
pub fn raise_peak<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    held: &Top<Chips, KvHeads, Groups>,
) -> Peak<Chips, KvHeads, Groups> {
    zip_with(
        device,
        ZipWith::<Peak<Chips, KvHeads, Groups>>::eights(|x, held| x.plain().max(held)),
        (peak.view(), held),
    )
}

/// Factor `exp(running - raised)` of what block `.1` summed so far.
pub fn decay_peak<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    peaks: &Peaks<Chips, QAxis, KvHeads, Groups>,
    block: usize,
    top: &Top<Chips, KvHeads, Groups>,
) -> Peak<Chips, KvHeads, Groups> {
    zip_with(
        device,
        ZipWith::<Peak<Chips, KvHeads, Groups>>::on(|x, top| x.sub(top).exp()),
        (
            peaks
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
            top,
        ),
    )
}

/// Holds a factor a row as a vector operand.
pub fn share_operand<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    kept: &Peak<Chips, KvHeads, Groups>,
) -> Share<Chips, KvHeads, Groups> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        kept.view(),
    )
}

/// Running products of block `.1`, times a factor a row.
pub fn decay_product<
    Chips: M + 'static,
    QAxis: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    products: &Products<Chips, QAxis, KvHeads, Groups, Head>,
    block: usize,
    share: &Share<Chips, KvHeads, Groups>,
) -> Product<Chips, KvHeads, Groups, Head> {
    zip_with(
        device,
        ZipWith::<Product<Chips, KvHeads, Groups, Head>>::on(|x, share| x.mul(share)),
        (
            products
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProduct<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
            share,
        ),
    )
}
