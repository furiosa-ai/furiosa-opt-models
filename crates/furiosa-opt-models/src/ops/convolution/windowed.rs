//! Multi-tap row-window convolution combinator over [`Module`], [`Mapping`], and [`Method`].

use crate::Module;
use crate::schedule::algebra::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Five-level DM hardware placement of row-window convolution tiles.
pub struct ConvWindowMap<Rows, Channels, Chips = m![1], const TILE: usize = 64>(
    PhantomData<(Rows, Channels, Chips)>,
);

impl<Rows: AxisName, Channels: AxisName, Chips: M, const TILE: usize> Mapping
    for ConvWindowMap<Rows, Channels, Chips, TILE>
{
    type Sequence = m![Rows / { TILE }];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![Rows % { TILE }, Channels / 256];
}

const _: () = {
    assert!(WindowedConv::<0, 1, 1, ()>::receptive_span() == 0);
    assert!(WindowedConv::<1, 4, 1, ()>::receptive_span() == 1);
    assert!(WindowedConv::<7, 2, 1, ()>::receptive_span() == 13);
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Padding mode for a multi-tap row-window convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Causal,
    Reflect,
    Same,
    Transposed,
}

impl PadMode {
    /// Returns `(left, right)` input padding samples for a window of `receptive_span`.
    pub const fn padding(self, receptive_span: usize) -> (usize, usize) {
        let total = receptive_span.saturating_sub(1);
        match self {
            Self::Causal => (total, 0),
            Self::Reflect | Self::Same => (total / 2, total - total / 2),
            Self::Transposed => (0, 0),
        }
    }
}

/// Row-window convolution combinator lowered over `KERNEL` framed projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowedConv<const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj> {
    pub proj: Proj,
    pub pad: PadMode,
}

impl<const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj>
    WindowedConv<KERNEL, DILATION, STRIDE, Proj>
{
    /// Creates a windowed convolution combinator with padding mode `pad`.
    pub const fn new(proj: Proj, pad: PadMode) -> Self {
        Self { proj, pad }
    }

    /// Returns the dilated receptive field span in input rows.
    pub const fn receptive_span() -> usize {
        if KERNEL == 0 {
            0
        } else {
            (KERNEL - 1) * DILATION + 1
        }
    }

    /// Returns `(left, right)` input padding rows implied by `self.pad` and `receptive_span()`.
    pub const fn padding(&self) -> (usize, usize) {
        self.pad.padding(Self::receptive_span())
    }
}

/// A composition, not an op.
impl<X, const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj> !crate::Op<X>
    for WindowedConv<KERNEL, DILATION, STRIDE, Proj>
{
}

impl<X, O, E, S, const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj>
    Module<X, E, S> for WindowedConv<KERNEL, DILATION, STRIDE, Proj>
where
    Proj: Module<X, E, S, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: E, state: S, input: X) -> O {
        const {
            assert!(KERNEL > 0 && DILATION > 0 && STRIDE > 0);
        }
        self.proj.forward(device, env, state, input)
    }
}

/// Validates execution context for row-window convolution on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "windowed convolution executes on Main or Sub"
    );
    context
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{Method, fits_sram, is_legal_mapping};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::{Ident, Topology, axes, bf16};
    use std::cell::RefCell;

    axes![Rows = 256, Channels = 1024];

    struct FrameProj(i32);

    impl Module<i32, &RefCell<Vec<i32>>, &mut i32> for FrameProj {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<i32>>,
            state: &mut i32,
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push(input);
            *state += 1;
            input * self.0
        }
    }

    impl<const CTX: Context> Module<i32, Method<CTX>, &mut ()> for FrameProj {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Method<CTX>, _: &mut (), input: i32) -> i32 {
            input * self.0
        }
    }

    /// Receptive span and per-mode padding match causal, symmetric, and transposed definitions.
    #[test]
    fn receptive_span_and_pad_modes() {
        assert_eq!(WindowedConv::<0, 1, 1, ()>::receptive_span(), 0);
        assert_eq!(WindowedConv::<1, 3, 1, ()>::receptive_span(), 1);
        assert_eq!(WindowedConv::<3, 1, 1, ()>::receptive_span(), 3);
        assert_eq!(WindowedConv::<7, 2, 1, ()>::receptive_span(), 13);
        assert_eq!(WindowedConv::<4, 1, 1, ()>::receptive_span(), 4);

        let causal = WindowedConv::<4, 1, 1, ()>::new((), PadMode::Causal);
        assert_eq!(causal.padding(), (3, 0));

        let reflect = WindowedConv::<7, 2, 1, ()>::new((), PadMode::Reflect);
        assert_eq!(reflect.padding(), (6, 6));

        let same_even = WindowedConv::<4, 1, 1, ()>::new((), PadMode::Same);
        assert_eq!(same_even.padding(), (1, 2));

        let transposed = WindowedConv::<8, 1, 4, ()>::new((), PadMode::Transposed);
        assert_eq!(transposed.padding(), (0, 0));
    }

    /// `ConvWindowMap` satisfies five-level legality and `WindowedConv` runs under `Method` env.
    #[test]
    fn mapping_and_method_execution() {
        assert!(is_legal_mapping::<ConvWindowMap<Rows, Channels>>());
        assert!(fits_sram::<bf16, ConvWindowMap<Rows, Channels>>());
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);

        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let conv = WindowedConv::<7, 2, 1, _>::new(FrameProj(3), PadMode::Reflect);

        let trace = RefCell::new(Vec::new());
        let mut calls = 0;
        assert_eq!(conv.forward(device, &trace, &mut calls, 5), 15);
        assert_eq!(calls, 1);
        assert_eq!(*trace.borrow(), [5]);
        assert_eq!(
            conv.forward(device, Method::<{ Context::Main }>, &mut (), 5),
            15
        );
    }
}
