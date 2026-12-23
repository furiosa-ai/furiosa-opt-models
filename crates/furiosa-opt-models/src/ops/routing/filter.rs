//! Slice-local hardware `vector_filter` compaction leaf (`Filter`) with per-slice kept counts.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::Flat;
use crate::specialize::VRF;

const NONZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

const fn tag_nonzero() -> TagMode<i32> {
    TagMode::Comparison([Cmp::Equal(0i32), Cmp::False, Cmp::False, Cmp::False])
}

/// Distinct compacted output axis so `vector_filter` never reuses an input stream axis label.
#[derive(Clone, Debug)]
struct Kept<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for Kept<E> {
    const NAME: Ident = Ident::new("Kept");
    const SIZE: usize = E::SIZE;
}

mod sealed {
    use furiosa_opt_std::prelude::*;

    use super::Dm;

    pub trait Sealed: VeScalar + MaterializableScalar {
        fn compact<X: M, C: M, S: M, SrcE: M + 'static, DstE: M + 'static>(
            d: &mut Device,
            values: &Dm<Self, X, C, S, SrcE>,
            mask: &Dm<i32, X, C, S, SrcE>,
            counts: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
        ) -> Dm<Self, X, C, S, DstE>;
    }
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
type FlatSrc<E> = Symbol<Flat<E>>;
type KeptDst<E> = Symbol<Kept<E>>;

/// 32-bit Vector Engine scalar (`i32` or `f32`) compacted by [`Filter`].
pub trait FilterScalar: sealed::Sealed {}

/// Compacts slice-local elements whose mask is nonzero (`!= 0`) into a bounded `Dst` prefix
/// alongside per-slice kept counts (`Dm<i32, X, C, S, m![1 # 8]>`).
///
/// Unused tail slots past `count` are zero-filled (`0` / `0.0`). Slices keeping more than
/// `Dst::SIZE` elements wrap modulo `Dst::SIZE` flits per hardware `vector_filter` semantics,
/// while the returned count always reports the full number of matching input elements.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Filter<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Filter<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

const fn assert_bounds<SrcE: M, DstE: M>(vrf_payload: bool) {
    assert!(
        SrcE::SIZE > 0 && SrcE::SIZE.is_multiple_of(8),
        "Filter requires a positive flit-aligned (multiple of 8) source extent"
    );
    assert!(
        DstE::SIZE > 0 && DstE::SIZE.is_multiple_of(8),
        "Filter requires a positive flit-aligned (multiple of 8) destination extent"
    );
    if vrf_payload {
        assert!(
            SrcE::SIZE * 4 <= VRF,
            "Filter masked payload exceeds 8 KiB per-slice VRF capacity"
        );
    }
}

fn count_nonzero<X: M, C: M, S: M, SrcE: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    mask: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>>,
) -> Dm<i32, X, C, S, m![1 # 8]> {
    main.begin(mask)
        .fetch::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
        .collect::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(tag_nonzero())
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(NONZERO, 1i32))
        .vector_narrow_split::<m![{ FlatSrc<SrcE> } / 4], m![{ FlatSrc<SrcE> } % 4]>()
        .vector_intra_slice_reduce::<Flat<SrcE>, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn zero_kept<D: VeScalar + MaterializableScalar, X: M, C: M, S: M, DstE: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    seed: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
) -> Dm<D, X, C, S, KeptDst<DstE>> {
    let init: Dm<D, X, C, S, m![{ KeptDst<DstE> } / 8, 1 # 8]> = main
        .begin(seed)
        .fetch::<m![{ KeptDst<DstE> } / 8], m![1 # 8]>()
        .collect::<m![{ KeptDst<DstE> } / 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<D>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: `(DstE::SIZE / 8) * 8 == DstE::SIZE`, preserving slice ownership and element order.
    unsafe { init.reshape() }
}

fn load_vrf<D: VeScalar + MaterializableScalar, X: M, C: M, S: M, SrcE: M + 'static>(
    sub: &mut TuContext<{ Tu::Sub }>,
    values: &Dm<D, X, C, S, SrcE>,
) -> VrfTensor<D, X, C, S, FlatSrc<SrcE>> {
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat: DmTensorView<'_, D, X, C, S, FlatSrc<SrcE>> = unsafe { values.view().reshape() };
    sub.begin(flat)
        .fetch::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
        .collect::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
        .to_vrf()
}

impl sealed::Sealed for i32 {
    fn compact<X: M, C: M, S: M, SrcE: M + 'static, DstE: M + 'static>(
        d: &mut Device,
        values: &Dm<Self, X, C, S, SrcE>,
        mask: &Dm<i32, X, C, S, SrcE>,
        counts: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
    ) -> Dm<Self, X, C, S, DstE> {
        let pay_vrf = load_vrf(&mut d.sub, values);
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let mask_flat: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>> =
            unsafe { mask.view().reshape() };
        // Zero-init destination so flits past `ceil(count / 8)` stay deterministic zero.
        let mut out = zero_kept::<i32, X, C, S, DstE>(&mut d.main, counts);
        d.main
            .begin(mask_flat)
            .fetch::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .collect::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(tag_nonzero())
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(NONZERO, &pay_vrf))
            .vector_filter::<m![{ KeptDst<DstE> } / 8]>(NONZERO)
            .vector_final()
            .commit_trim::<m![{ KeptDst<DstE> } % 8]>()
            .commit_view(out.view_mut());
        drop(pay_vrf);
        // SAFETY: `Kept<DstE>::SIZE == DstE::SIZE`, preserving slice ownership and element order.
        unsafe { out.reshape() }
    }
}

impl sealed::Sealed for f32 {
    fn compact<X: M, C: M, S: M, SrcE: M + 'static, DstE: M + 'static>(
        d: &mut Device,
        values: &Dm<Self, X, C, S, SrcE>,
        mask: &Dm<i32, X, C, S, SrcE>,
        counts: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
    ) -> Dm<Self, X, C, S, DstE> {
        let pay_vrf = load_vrf(&mut d.sub, values);
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let mask_flat: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>> =
            unsafe { mask.view().reshape() };
        // Zero-init destination so flits past `ceil(count / 8)` stay deterministic +0.0.
        let mut out = zero_kept::<f32, X, C, S, DstE>(&mut d.main, counts);
        d.main
            .begin(mask_flat)
            .fetch::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .collect::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(tag_nonzero())
            .vector_reinterpret::<f32>()
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(NONZERO, &pay_vrf))
            .vector_filter::<m![{ KeptDst<DstE> } / 8]>(NONZERO)
            .vector_final()
            .commit_trim::<m![{ KeptDst<DstE> } % 8]>()
            .commit_view(out.view_mut());
        drop(pay_vrf);
        // SAFETY: `Kept<DstE>::SIZE == DstE::SIZE`, preserving slice ownership and element order.
        unsafe { out.reshape() }
    }
}

impl FilterScalar for i32 {}
impl FilterScalar for f32 {}

/// Self-filtered 1-stream compaction keeping nonzero `i32` elements with zero VRF usage.
impl<'a, X: M, C: M, S: M, SrcE: M + 'static, DstE: M + 'static> Op<&'a Dm<i32, X, C, S, SrcE>>
    for Filter<Dm<i32, X, C, S, DstE>, Direct<Main>>
{
    type Output = (Dm<i32, X, C, S, DstE>, Dm<i32, X, C, S, m![1 # 8]>);

    fn forward(&self, d: &mut Device, values: &'a Dm<i32, X, C, S, SrcE>) -> Self::Output {
        const { assert_bounds::<SrcE, DstE>(false) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let src_flat: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>> =
            unsafe { values.view().reshape() };
        let counts = count_nonzero::<X, C, S, SrcE>(&mut d.main, src_flat.clone());
        let mut out = zero_kept::<i32, X, C, S, DstE>(&mut d.main, counts.view());
        d.main
            .begin(src_flat)
            .fetch::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .collect::<m![{ FlatSrc<SrcE> } / 8], m![{ FlatSrc<SrcE> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(tag_nonzero())
            .vector_filter::<m![{ KeptDst<DstE> } / 8]>(NONZERO)
            .vector_final()
            .commit_trim::<m![{ KeptDst<DstE> } % 8]>()
            .commit_view(out.view_mut());
        // SAFETY: `Kept<DstE>::SIZE == DstE::SIZE`, preserving slice ownership and element order.
        (unsafe { out.reshape() }, counts)
    }
}

/// 1-stream masked compaction: `(values, mask) -> (compacted_values, counts)`.
impl<'a, 'b, D: FilterScalar, X: M, C: M, S: M, SrcE: M + 'static, DstE: M + 'static>
    Op<(&'a Dm<D, X, C, S, SrcE>, &'b Dm<i32, X, C, S, SrcE>)>
    for Filter<Dm<D, X, C, S, DstE>, Direct<Main>>
{
    type Output = (Dm<D, X, C, S, DstE>, Dm<i32, X, C, S, m![1 # 8]>);

    fn forward(
        &self,
        d: &mut Device,
        (values, mask): (&'a Dm<D, X, C, S, SrcE>, &'b Dm<i32, X, C, S, SrcE>),
    ) -> Self::Output {
        const { assert_bounds::<SrcE, DstE>(true) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let mask_flat: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>> =
            unsafe { mask.view().reshape() };
        let counts = count_nonzero::<X, C, S, SrcE>(&mut d.main, mask_flat);
        let out = D::compact::<X, C, S, SrcE, DstE>(d, values, mask, counts.view());
        (out, counts)
    }
}

/// 2-stream paired masked compaction: `(values_a, values_b, mask) -> (compacted_a, compacted_b, counts)`.
impl<
    'a,
    'b,
    'c,
    Da: FilterScalar,
    Db: FilterScalar,
    X: M,
    C: M,
    S: M,
    SrcE: M + 'static,
    DstE: M + 'static,
>
    Op<(
        &'a Dm<Da, X, C, S, SrcE>,
        &'b Dm<Db, X, C, S, SrcE>,
        &'c Dm<i32, X, C, S, SrcE>,
    )> for Filter<Dm<Da, X, C, S, DstE>, Direct<Main>>
{
    type Output = (
        Dm<Da, X, C, S, DstE>,
        Dm<Db, X, C, S, DstE>,
        Dm<i32, X, C, S, m![1 # 8]>,
    );

    fn forward(
        &self,
        d: &mut Device,
        (values_a, values_b, mask): (
            &'a Dm<Da, X, C, S, SrcE>,
            &'b Dm<Db, X, C, S, SrcE>,
            &'c Dm<i32, X, C, S, SrcE>,
        ),
    ) -> Self::Output {
        const { assert_bounds::<SrcE, DstE>(true) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let mask_flat: DmTensorView<'_, i32, X, C, S, FlatSrc<SrcE>> =
            unsafe { mask.view().reshape() };
        let counts = count_nonzero::<X, C, S, SrcE>(&mut d.main, mask_flat);
        let out_a = Da::compact::<X, C, S, SrcE, DstE>(d, values_a, mask, counts.view());
        let out_b = Db::compact::<X, C, S, SrcE, DstE>(d, values_b, mask, counts.view());
        (out_a, out_b, counts)
    }
}
