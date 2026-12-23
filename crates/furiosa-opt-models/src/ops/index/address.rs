//! Checked position-to-byte-offset conversion (`Offsets<STRIDE>`) without DMA.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::{Flat, add::Term};

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

const fn assert_stride<const STRIDE: usize>() {
    assert!(
        STRIDE > 0,
        "Offsets requires a positive physical byte stride"
    );
    assert!(
        STRIDE <= i32::MAX as usize,
        "Offsets stride exceeds signed 32-bit byte offset range"
    );
}

/// Converts valid positions `0 <= pos <= i32::MAX / STRIDE` into `pos * STRIDE` on `Main` VE,
/// mapping out-of-range inputs to negative sentinel `-1` instead of clamping to slot `0`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Offsets<const STRIDE: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const STRIDE: usize, Dst, Exec> Offsets<STRIDE, Dst, Exec> {
    pub const fn new() -> Self {
        const { assert_stride::<STRIDE>() };
        Self(PhantomData)
    }
}

fn cmp_mask<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, E>,
    cmp: Cmp<i32>,
    guard: TagGuard,
) -> DmTensor<i32, X, C, S, E> {
    main.begin(src)
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([cmp; 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(guard, -1i32))
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn logic_zip<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
    op: LogicBinaryOpI32,
) -> DmTensor<i32, X, C, S, E> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
        .vector_logic_zip(op)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

impl<'a, const STRIDE: usize, X: M, C: M, S: M, E: M + 'static> Op<&'a DmTensor<i32, X, C, S, E>>
    for Offsets<STRIDE, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        positions: &'a DmTensor<i32, X, C, S, E>,
    ) -> Self::Output {
        const {
            assert_stride::<STRIDE>();
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        let max_pos = (i32::MAX as usize / STRIDE) as i32;
        // SAFETY: flattening preserves slice ownership and contiguous slot coordinates.
        let flat = unsafe { positions.view().reshape::<X, C, S, FlatE<E>>() };
        let main = &mut device.main;
        let lo_ok = cmp_mask(main, flat.clone(), Cmp::Less(0i32), BIT0_ZERO);
        let hi_ok = cmp_mask(main, flat.clone(), Cmp::Greater(max_pos), BIT0_ZERO);
        let valid = logic_zip(main, lo_ok.view(), hi_ok.view(), LogicBinaryOpI32::BitAnd);
        let invalid = cmp_mask(main, valid.view(), Cmp::Equal(0i32), BIT0_ONE);
        let safe_pos = logic_zip(main, flat, valid.view(), LogicBinaryOpI32::BitAnd);
        let scaled: DmTensor<i32, X, C, S, FlatE<E>> = main
            .begin(safe_pos.view())
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, STRIDE as i32)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        let guarded = logic_zip(main, scaled.view(), valid.view(), LogicBinaryOpI32::BitAnd);
        let out = logic_zip(
            main,
            guarded.view(),
            invalid.view(),
            LogicBinaryOpI32::BitOr,
        );
        // SAFETY: inverse of the local flattening above, preserving every slot coordinate.
        unsafe { out.reshape() }
    }
}

impl<'a, 'b, const STRIDE: usize, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>)>
    for Offsets<STRIDE, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (slots, scratch): (&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>),
    ) -> Self::Output {
        const {
            assert_stride::<STRIDE>();
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        let max_pos = (i32::MAX as usize / STRIDE) as i32;
        // SAFETY: flattening preserves slice ownership and contiguous slot coordinates.
        let s_f = unsafe { slots.view().reshape::<X, C, S, FlatE<E>>() };
        // SAFETY: flattening preserves slice ownership and contiguous slot coordinates.
        let sc_f = unsafe { scratch.view().reshape::<X, C, S, FlatE<E>>() };
        let main = &mut device.main;
        let lo_ok = cmp_mask(main, s_f.clone(), Cmp::Less(0i32), BIT0_ZERO);
        let valid = if const { STRIDE == 1 } {
            lo_ok
        } else {
            let hi_ok = cmp_mask(main, s_f.clone(), Cmp::Greater(max_pos), BIT0_ZERO);
            logic_zip(main, lo_ok.view(), hi_ok.view(), LogicBinaryOpI32::BitAnd)
        };
        let invalid = cmp_mask(main, valid.view(), Cmp::Equal(0i32), BIT0_ONE);
        let kept = logic_zip(main, s_f, valid.view(), LogicBinaryOpI32::BitAnd);
        let fallback = logic_zip(main, sc_f, invalid.view(), LogicBinaryOpI32::BitAnd);
        let sel = logic_zip(main, kept.view(), fallback.view(), LogicBinaryOpI32::BitOr);
        if const { STRIDE == 1 } {
            // SAFETY: inverse of the local flattening above, preserving every slot coordinate.
            return unsafe { sel.reshape() };
        }
        let scaled: DmTensor<i32, X, C, S, FlatE<E>> = main
            .begin(sel.view())
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, STRIDE as i32)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        // SAFETY: inverse of the local flattening above, preserving every slot coordinate.
        unsafe { scaled.reshape() }
    }
}
