//! Contiguous prompt panels and feature blocks within a panel.

use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The number of complete panels in the launch's row envelope.
#[derive(Clone, Debug)]
pub(crate) struct Count<R, T>(PhantomData<(R, T)>);

impl<R: AxisName, T: AxisName> AxisName for Count<R, T> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = {
        assert!(T::SIZE > 0 && R::SIZE.is_multiple_of(T::SIZE));
        R::SIZE / T::SIZE
    };
}

type N<R, T> = Symbol<Count<R, T>>;

pub(crate) type FeatureBlock<W, H, T> = m![W / ({ Symbol<H> }), T, W % ({ Symbol<H> })];

/// Each panel stores all its rows for one feature block before the next block.
pub(crate) struct FeaturePanels<W: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M>(
    pub(crate) HbmTensor<bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]>,
);

pub(crate) fn read<R: AxisName, T: AxisName, C: M, D: MaterializableScalar, W: AxisName>(
    input: &HbmTensor<D, C, m![R, W]>,
    panel: usize,
) -> HbmTensor<D, C, m![T, W]> {
    // SAFETY: the panel contains a contiguous, aligned group of rows in the input.
    unsafe {
        input
            .view()
            .reshape::<C, m![{ N<R, T> }, T, W]>()
            .tile::<m![{ N<R, T> }], 1, m![{ m![{ N<R, T> } = 1 # ({ N<R, T> }), T] }, W]>(panel)
            .alias()
    }
}

pub(crate) fn write<R: AxisName, T: AxisName, C: M, W: AxisName>(
    device: &mut Device,
    output: &mut HbmTensor<bf16, C, m![R, W]>,
    panel: usize,
    rows: &HbmTensor<bf16, C, m![T, W]>,
) {
    // SAFETY: the target's panel is the same contiguous row-major block.
    let target = unsafe { output.view_mut().reshape::<C, m![{ N<R, T> }, T, W]>() };
    rows.view().to_hbm_view(
        &mut device.tdma,
        target.tile::<m![{ N<R, T> }], 1, m![{ m![{ N<R, T> } = 1 #{!} ({ N<R, T> }), T] }, W]>(
            panel,
        ),
    );
}
