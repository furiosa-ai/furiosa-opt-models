//! Contiguous prompt panels and feature blocks within a panel.

use core::marker::PhantomData;

use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, prelude::*, view};

/// The number of complete panels in the launch's row envelope.
#[derive(Clone, Debug)]
pub(crate) struct Count<R, T>(PhantomData<(R, T)>);

impl<R: AxisName, T: AxisName> AxisName for Count<R, T> {
    const NAME: Ident = Ident::new("Panels");
    const SIZE: usize = {
        assert!(T::SIZE > 0 && R::SIZE.is_multiple_of(T::SIZE));
        R::SIZE / T::SIZE
    };
}

type N<R, T> = Symbol<Count<R, T>>;

pub(crate) type FeatureBlock<W, H, T> = m![W / ({ Symbol<H> }), T, W % ({ Symbol<H> })];

/// Each panel stores all its rows for one feature block before the next block.
pub struct FeaturePanels<W: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M>(
    HbmTensor<bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]>,
);

impl<W: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> FeaturePanels<W, H, R, T, C> {
    pub(crate) fn new() -> Self {
        Self(hbm())
    }

    #[cfg(test)]
    pub(crate) fn from_tensor(
        tensor: HbmTensor<bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]>,
    ) -> Self {
        Self(tensor)
    }

    pub(crate) fn tensor(&self) -> &HbmTensor<bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]> {
        &self.0
    }

    pub(crate) fn view_mut(
        &mut self,
    ) -> HbmTensorViewMut<'_, bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]> {
        self.0.view_mut()
    }

    pub(crate) fn into_tensor(
        self,
    ) -> HbmTensor<bf16, C, m![{ N<R, T> }, { FeatureBlock<W, H, T> }]> {
        self.0
    }
}

impl<R: AxisName, T: AxisName> Count<R, T> {
    /// Panel `panel` of the rows.
    #[inline(always)]
    pub(crate) fn read<C: M, D: MaterializableScalar, W: AxisName>(
        input: &HbmTensor<D, C, m![R, W]>,
        panel: usize,
    ) -> view::Alias<'_, HbmTensor<D, C, m![T, W]>> {
        view::alias_tile::<m![{ N<R, T> }], 1, m![T, W], m![T, W], _, _, _>(input, panel)
    }

    /// `rows` as panel `panel` of `output`.
    #[inline(always)]
    #[expect(dead_code, reason = "no model writes its panels through it")]
    pub(crate) fn write<C: M, W: AxisName>(
        device: &mut Device,
        output: &mut HbmTensor<bf16, C, m![R, W]>,
        panel: usize,
        rows: &HbmTensor<bf16, C, m![T, W]>,
    ) {
        let target =
            view::relabel::<HbmTensorViewMut<_, C, m![{ N<R, T> }, T, W]>, _>(output.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows.view(),
                view::tile::<
                    m![{ N<R, T> }],
                    1,
                    m![{ m![{ N<R, T> } = 1 #{!} ({ N<R, T> }), T] }, W],
                    _,
                >(target, panel),
            ),
        );
    }

    /// Panel `panel` of rows of heads.
    #[inline(always)]
    pub(crate) fn heads<C: M, Heads: AxisName, Head: AxisName>(
        input: &HbmTensor<bf16, C, m![R, Heads, Head]>,
        panel: usize,
    ) -> view::Alias<'_, HbmTensor<bf16, C, m![T, Heads, Head]>> {
        view::alias_tile::<m![{ N<R, T> }], 1, m![T, Heads, Head], m![T, Heads, Head], _, _, _>(
            input, panel,
        )
    }

    /// `rows` of heads as panel `panel` of `output`.
    #[inline(always)]
    pub(crate) fn land<C: M, Heads: AxisName, Head: AxisName>(
        device: &mut Device,
        output: &mut HbmTensor<bf16, C, m![R, Heads, Head]>,
        panel: usize,
        rows: &HbmTensor<bf16, C, m![T, Heads, Head]>,
    ) {
        let target = view::relabel::<HbmTensorViewMut<_, C, m![{ N<R, T> }, T, Heads, Head]>, _>(
            output.view_mut(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows.view(),
                view::tile::<
                    m![{ N<R, T> }],
                    1,
                    m![ { N<R, T> } = 1 #{!} ({ N<R, T> }), T, Heads, Head ],
                    _,
                >(target, panel),
            ),
        );
    }
}
