//! Multi-stream hyper-connection residual combinator with single-wave and chunked DM mappings.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{Context, MAX_SLICES, Mapping};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Maximum live rows mapped at one row per slice across a single chip's 512 slices.
pub const SINGLE_WAVE_MAX_ROWS: u16 = MAX_SLICES as u16;

/// Tile row height used when live rows exceed one single-wave pass.
pub const CHUNK_ROWS: u16 = 64;
const CHUNK: usize = CHUNK_ROWS as usize;

/// Five-level DM hardware mapping for multi-stream hyper-connection mixing.
pub struct HyperMap<Rows, Width, Chips = m![1]>(PhantomData<(Rows, Width, Chips)>);

impl<Rows: AxisName, Width: AxisName, Chips: M> Mapping for HyperMap<Rows, Width, Chips> {
    type Sequence = m![Rows / { CHUNK }];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![Rows % { CHUNK }, Width / 256];
}

/// Multi-stream hyper-connection composing `expand`, `mix`, and residual `collapse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Expand, Mix, Collapse))]
pub struct HyperMix<const STREAMS: usize, const LOW: usize, Expand, Mix, Collapse> {
    pub expand: Expand,
    pub mix: Mix,
    pub collapse: Collapse,
}

impl<const STREAMS: usize, const LOW: usize, Expand, Mix, Collapse>
    HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
{
    /// Creates a multi-stream hyper-connection combinator.
    pub const fn new(expand: Expand, mix: Mix, collapse: Collapse) -> Self {
        assert!(
            Self::is_valid_geometry(),
            "hyper-connection requires 1..=8 streams and positive low-rank width"
        );
        Self {
            expand,
            mix,
            collapse,
        }
    }

    /// Returns whether stream count and low-rank projection width are within hardware limits.
    pub const fn is_valid_geometry() -> bool {
        matches!(STREAMS, 1..=8) && LOW > 0
    }
}

/// A composition, not an op.
impl<const STREAMS: usize, const LOW: usize, X, Expand, Mix, Collapse> !crate::Op<X>
    for HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
{
}

impl<const STREAMS: usize, const LOW: usize, X, A, B, O, S, Expand, Mix, Collapse, Env: Copy>
    Module<X, Env, S> for HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
where
    Expand: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = A>,
    Mix: for<'a> Module<&'a A, Env, S, Output = B>,
    Collapse: for<'d, 'x, 'b> Module<(&'x X, &'b B), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        let expanded = self.expand.forward(&mut *device, env, &mut (), &input);
        let mixed = self.mix.forward(&mut *device, env, state, &expanded);
        self.collapse
            .forward(device, env, &mut (), (&input, &mixed))
    }
}

const _: () = {
    assert!(HyperMix::<4, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<0, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<9, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<4, 0, (), (), ()>::is_valid_geometry());
    assert!(uses_single_wave(1));
    assert!(uses_single_wave(SINGLE_WAVE_MAX_ROWS));
    assert!(!uses_single_wave(0));
    assert!(!uses_single_wave(SINGLE_WAVE_MAX_ROWS + 1));
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Returns whether `live_rows` fits in a single 1-row-per-slice wave across one chip's 512 slices.
pub const fn uses_single_wave(live_rows: u16) -> bool {
    matches!(live_rows, 1..=SINGLE_WAVE_MAX_ROWS)
}

/// Validates execution context for hyper-connection mixing on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "hyper-connection executes on Main or Sub"
    );
    context
}

#[cfg(test)]
mod tests {
    use super::{HyperMap, HyperMix, context, uses_single_wave};
    use crate::Module;
    use crate::schedule::algebra::{Context, Method, fits_sram, is_legal_mapping};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use std::cell::RefCell;

    axes![Rows = 512, Hidden = 1024];

    struct Scale<'t>(i32, Option<&'t RefCell<Vec<i32>>>);

    impl<E> Module<&i32, E, &mut ()> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: E, _: &mut (), input: &i32) -> i32 {
            if let Some(trace) = self.1 {
                trace.borrow_mut().push(self.0);
            }
            input * self.0
        }
    }

    struct MixBranch<'t>(i32, &'t RefCell<Vec<i32>>);

    impl<E> Module<&i32, E, &mut i32> for MixBranch<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: E, state: &mut i32, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            *state += *input;
            input + self.0
        }
    }

    struct Fold<'t>(Option<&'t RefCell<Vec<i32>>>);

    impl<E> Module<(&i32, &i32), E, &mut ()> for Fold<'_> {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            _: E,
            _: &mut (),
            (residual, mixed): (&i32, &i32),
        ) -> i32 {
            if let Some(trace) = self.0 {
                trace.borrow_mut().push(0);
            }
            residual + mixed
        }
    }

    /// Single-wave (`R <= 512`) vs chunked (`R > 512`) boundary enforces hardware slice limits.
    #[test]
    fn mapping_switches_between_single_wave_and_chunked_at_512_slices() {
        assert!(!uses_single_wave(0));
        assert!(uses_single_wave(1));
        assert!(uses_single_wave(512));
        assert!(!uses_single_wave(513));
        assert!(is_legal_mapping::<HyperMap<Rows, Hidden, m![1]>>());
        assert!(fits_sram::<bf16, HyperMap<Rows, Hidden, m![4]>>());
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// Hyper-connection rejects DMA execution contexts.
    #[test]
    #[should_panic(expected = "hyper-connection executes on Main or Sub")]
    fn context_rejects_tdma() {
        let _ = context(Context::Tdma);
    }

    /// Evaluates `expand -> mix(state) -> collapse(input, mixed)` in order under `Method`.
    #[test]
    fn preserves_hyper_mix_order_and_threads_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = RefCell::new(Vec::new());
        let mut state = 10;
        let block = HyperMix::<4, 1, _, _, _>::new(
            Scale(2, Some(&trace)),
            MixBranch(5, &trace),
            Fold(Some(&trace)),
        );
        let out = block.forward(device, Method::<{ Context::Sub }>, &mut state, 7);
        assert_eq!(out, 7 + (7 * 2 + 5));
        assert_eq!(state, 10 + 7 * 2);
        assert_eq!(*trace.borrow(), [2, 5, 0]);
    }
}
