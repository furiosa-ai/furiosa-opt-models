//! Pairwise prefix difference (`Difference`) and explicit mask selection (`Mask`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::add::Term;
use crate::ops::vector::Zip;

const NONZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Pairwise difference `out[*, t, u] = x[*, t] - x[*, u]` in FP32.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Difference<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Difference<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Zeroes entries where `mask == 0` by bitwise selection so rejected `NaN`/`Inf` never leaks.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Mask<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Mask<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

fn diff_nd<X: M, C: M, S: M, Lead: M, T: AxisName, U: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, f32, X, C, S, m![{ Lead }, T]>,
) -> DmTensor<f32, X, C, S, m![{ Lead }, T, U]> {
    const {
        assert!(
            T::SIZE == U::SIZE,
            "Difference requires matching T and U extents"
        );
        assert!(U::SIZE > 0 && U::SIZE.is_multiple_of(8));
    }
    let row_bc: DmTensor<f32, X, C, S, m![{ Lead }, T, U]> = main
        .begin(input.clone())
        .fetch::<m![{ Lead }, T, U / 8], m![U % 8]>()
        .collect::<m![{ Lead }, T, U / 8], m![U % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![U % 8]>()
        .commit();
    // SAFETY: T and U have equal extent and identical contiguous layout.
    let col_in: DmTensorView<'_, f32, X, C, S, m![{ Lead }, U]> = unsafe { input.reshape() };
    let col_bc: DmTensor<f32, X, C, S, m![{ Lead }, T, U]> = main
        .begin(col_in)
        .fetch::<m![{ Lead }, T, U / 8], m![U % 8]>()
        .collect::<m![{ Lead }, T, U / 8], m![U % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![U % 8]>()
        .commit();
    main.begin_interleaved::<Term, _, _, _, _, _>(row_bc.view(), col_bc.view())
        .fetch::<m![{ Lead }, T, U / 8, Term], m![U % 8]>()
        .collect::<m![{ Lead }, T, U / 8, Term], m![U % 8]>()
        .vector_init()
        .vector_zip::<Term, m![{ Lead }, T, U / 8], m![{ Lead }, T, U / 4], m![U % 4]>(
            FpBinaryOp::SubF,
        )
        .vector_final()
        .commit_trim::<m![U % 8]>()
        .commit()
}

impl<'a, X: M, C: M, S: M, T: AxisName, U: AxisName> Op<&'a DmTensor<f32, X, C, S, Symbol<T>>>
    for Difference<DmTensor<f32, X, C, S, m![T, U]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![T, U]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<f32, X, C, S, Symbol<T>>,
    ) -> Self::Output {
        // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, T]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe { diff_nd::<X, C, S, m![1], T, U>(&mut device.main, view).reshape() }
    }
}

impl<'a, X: M, C: M, S: M, Lead: M, T: AxisName, U: AxisName>
    Op<&'a DmTensor<f32, X, C, S, Pair<Lead, Symbol<T>>>>
    for Difference<DmTensor<f32, X, C, S, m![{ Lead }, T, U]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ Lead }, T, U]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<f32, X, C, S, Pair<Lead, Symbol<T>>>,
    ) -> Self::Output {
        diff_nd::<X, C, S, Lead, T, U>(&mut device.main, input.view())
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Op<(&'a DmTensor<f32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>)>
    for Mask<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (values, mask): (&'a DmTensor<f32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>),
    ) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        let bits: DmTensor<i32, X, C, S, E> = device
            .main
            .begin(mask.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(NONZERO, -1i32))
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit();
        // SAFETY: `i32` and `f32` occupy identical 4-byte cells in identical order for bitwise mask.
        let mask_f32: DmTensorView<'_, f32, X, C, S, E> = unsafe { bits.view().reinterpret() };
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(values.view(), mask_f32)
            .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
            .vector_logic_zip(LogicBinaryOpF32::BitAnd)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}
