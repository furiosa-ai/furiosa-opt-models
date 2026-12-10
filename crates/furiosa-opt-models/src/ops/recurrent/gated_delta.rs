//! Chunkwise WY gated-delta recurrence combinator over [`Module`], [`Mapping`], and [`Method`].

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{Context, Mapping};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Default chunk length in rows for chunkwise WY recurrence execution.
pub const CHUNK_SIZE: u16 = 32;

/// Five-level DM hardware placement of chunkwise gated-delta recurrence tiles.
pub struct GdnMap<Rows, ValHeads, HeadDim, Chips = m![1], const CHUNK: usize = 32>(
    PhantomData<(Rows, ValHeads, HeadDim, Chips)>,
);

impl<Rows: AxisName, ValHeads: AxisName, HeadDim: AxisName, Chips: M, const CHUNK: usize> Mapping
    for GdnMap<Rows, ValHeads, HeadDim, Chips, CHUNK>
{
    type Sequence = m![Rows / { CHUNK }];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![ValHeads];
    type InSlice = m![Rows % { CHUNK }, HeadDim];
}

const _: () = {
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::head_pad() == 16);
    assert!(GatedDelta::<4, 32, 128, 4, (), (), ()>::head_pad() == 32);
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<0, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<4, 6, 128, 4, (), (), ()>::fast_tiles32());
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Linear-time gated-delta recurrence composing `front`, `recurrence`, and `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Front, Recurrence, Out))]
pub struct GatedDelta<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> {
    pub front: Front,
    pub recurrence: Recurrence,
    pub out: Out,
}

impl<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
    /// Combines `front`, `recurrence`, and `out` into a gated-delta mixer.
    pub const fn new(front: Front, recurrence: Recurrence, out: Out) -> Self {
        Self {
            front,
            recurrence,
            out,
        }
    }

    /// Returns the padded value-head width used by chunkwise DM recurrence tiles.
    pub const fn head_pad() -> usize {
        if VAL_HEADS <= 16 { 16 } else { 32 }
    }

    /// Returns whether the head geometry satisfies the 32-tile fast recurrence path.
    pub const fn fast_tiles32() -> bool {
        VAL_HEADS.is_multiple_of(4) && KEY_HEADS > 0 && VAL_HEADS.is_multiple_of(KEY_HEADS)
    }
}

/// A composition, not an op.
impl<
    X,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> !crate::Op<X> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
}

impl<
    X,
    A,
    B,
    O,
    S,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
    Env: Copy,
> Module<X, Env, S> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
where
    Front: for<'d> Module<X, Env, &'d mut (), Output = A>,
    Recurrence: Module<A, Env, S, Output = B>,
    Out: for<'d> Module<B, Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        const {
            assert!(KEY_HEADS > 0 && VAL_HEADS > 0 && HEAD_DIM > 0 && TAPS > 0);
            assert!(VAL_HEADS.is_multiple_of(KEY_HEADS));
        }
        let prepared = self.front.forward(&mut *device, env, &mut (), input);
        let scanned = self.recurrence.forward(&mut *device, env, state, prepared);
        self.out.forward(device, env, &mut (), scanned)
    }
}

/// Validates execution context for gated-delta recurrence on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "gated-delta executes on Main or Sub"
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

    axes![Rows = 256, ValHeads = 16, HeadDim = 128];

    struct Stage(&'static str, i32);

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut ()> for Stage {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            _: &mut (),
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            input + self.1
        }
    }

    impl<const CTX: Context> Module<i32, Method<CTX>, &mut ()> for Stage {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Method<CTX>, _: &mut (), input: i32) -> i32 {
            input + self.1
        }
    }

    struct StatefulScan;

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut i32> for StatefulScan {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            state: &mut i32,
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push("recurrence");
            *state += input;
            *state
        }
    }

    /// `GdnMap` satisfies five-level legality and SRAM bounds across chip counts.
    #[test]
    fn mapping_and_context_contract() {
        assert!(is_legal_mapping::<GdnMap<Rows, ValHeads, HeadDim>>());
        assert!(fits_sram::<bf16, GdnMap<Rows, ValHeads, HeadDim, m![4]>>());
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// `GatedDelta` executes `front -> recurrence(state) -> out` and accepts `Method` env.
    #[test]
    fn executes_front_recurrence_out_and_method_env() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });

        let trace = RefCell::new(Vec::new());
        let mut state = 10;
        let gdn = GatedDelta::<4, 16, 128, 4, _, _, _>::new(
            Stage("front", 2),
            StatefulScan,
            Stage("out", 3),
        );
        let out = gdn.forward(device, &trace, &mut state, 5);
        assert_eq!(out, 20);
        assert_eq!(state, 17);
        assert_eq!(*trace.borrow(), ["front", "recurrence", "out"]);

        let plain = GatedDelta::<4, 16, 128, 4, _, _, _>::new(
            Stage("front", 2),
            Stage("rec", 4),
            Stage("out", 3),
        );
        assert_eq!(
            plain.forward(device, Method::<{ Context::Main }>, &mut (), 5),
            14
        );
    }
}
