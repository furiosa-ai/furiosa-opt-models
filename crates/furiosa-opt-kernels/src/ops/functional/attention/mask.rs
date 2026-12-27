//! Causal and visibility score masking (`Causal`), emitting `-inf` or `b(dot / sqrt(D))`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Contramap, Interleave, Map, Turn, ZipWith};

const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Rejects invalid/future cells with `-inf`, otherwise scales by `DIVISOR` (FP32 bits of `sqrt(D)`).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Causal<const DIVISOR: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const DIVISOR: usize, Dst, Exec> Causal<DIVISOR, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(
                DIVISOR != 0,
                "Causal requires a non-zero FP32 divisor bit pattern"
            );
        }
        Self(PhantomData)
    }
}

impl<
    'a,
    'b,
    'c,
    'd,
    const DIVISOR: usize,
    X: M,
    C: M,
    S: M,
    Lead: M + 'static,
    Q: AxisName,
    K: AxisName,
>
    Module<(
        &'a DmTensor<f32, X, C, S, m![{ Lead }, Q, K]>,
        &'b DmTensor<i32, X, C, S, m![{ Lead }, Q]>,
        &'c DmTensor<i32, X, C, S, m![{ Lead }, K]>,
        &'d DmTensor<i32, X, C, S, m![{ Lead }, K]>,
    )> for Causal<DIVISOR, DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]>;

    fn forward(
        &self,
        device: &mut Device,
        (dots, q_pos, k_pos, visible): (
            &'a DmTensor<f32, X, C, S, m![{ Lead }, Q, K]>,
            &'b DmTensor<i32, X, C, S, m![{ Lead }, Q]>,
            &'c DmTensor<i32, X, C, S, m![{ Lead }, K]>,
            &'d DmTensor<i32, X, C, S, m![{ Lead }, K]>,
        ),
    ) -> Self::Output {
        causal_nd::<DIVISOR, _, _, _, _, _, _>(
            device,
            dots.view(),
            q_pos.view(),
            k_pos.view(),
            visible.view(),
        )
    }
}

impl<'a, 'b, 'c, 'd, const DIVISOR: usize, X: M, C: M, S: M, Q: AxisName, K: AxisName>
    Module<(
        &'a DmTensor<f32, X, C, S, m![Q, K]>,
        &'b DmTensor<i32, X, C, S, Symbol<Q>>,
        &'c DmTensor<i32, X, C, S, Symbol<K>>,
        &'d DmTensor<i32, X, C, S, Symbol<K>>,
    )> for Causal<DIVISOR, DmTensor<bf16, X, C, S, m![Q, K]>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, m![Q, K]>;

    fn forward(
        &self,
        device: &mut Device,
        (dots, q_pos, k_pos, visible): (
            &'a DmTensor<f32, X, C, S, m![Q, K]>,
            &'b DmTensor<i32, X, C, S, Symbol<Q>>,
            &'c DmTensor<i32, X, C, S, Symbol<K>>,
            &'d DmTensor<i32, X, C, S, Symbol<K>>,
        ),
    ) -> Self::Output {
        // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
        let (d, q, k, v) = unsafe {
            (
                dots.view().reshape::<X, C, S, m![1, Q, K]>(),
                q_pos.view().reshape::<X, C, S, m![1, Q]>(),
                k_pos.view().reshape::<X, C, S, m![1, K]>(),
                visible.view().reshape::<X, C, S, m![1, K]>(),
            )
        };
        // SAFETY: inverse of the unit leading axis above.
        unsafe { causal_nd::<DIVISOR, X, C, S, m![1], Q, K>(device, d, q, k, v).reshape() }
    }
}

/// `fill` where a value's comparison is what `guard` asks for, and zero elsewhere.
fn mask_where<X: M, C: M, S: M, E: M>(
    device: &mut Device,
    src: DmTensorView<'_, i32, X, C, S, E>,
    cmp: Cmp<i32>,
    guard: TagGuard,
    fill: i32,
) -> DmTensor<i32, X, C, S, E> {
    ZipWith::<DmTensor<i32, _, _, _, _>>::tagged(Main, [cmp; 4], |x, (guard, fill)| {
        x.and(0i32).or(Branched::imm(guard, fill))
    })
    .forward(device, (src, (guard, fill)))
}

fn bit_and<X: M, C: M, S: M, Lead: M + 'static, Q: AxisName, K: AxisName>(
    device: &mut Device,
    a: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q, K]>,
    b: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q, K]>,
) -> DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> {
    ZipWith::<DmTensor<i32, _, _, _, _>, Interleave<m![{ Lead }, Q, K / 8]>>::words(
        Main,
        |pair, ()| pair.zip_and(),
    )
    .forward(device, (a, b, ()))
}

fn causal_nd<
    const DIVISOR: usize,
    X: M,
    C: M,
    S: M,
    Lead: M + 'static,
    Q: AxisName,
    K: AxisName,
>(
    device: &mut Device,
    dots: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]>,
    q_pos: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q]>,
    k_pos: DmTensorView<'_, i32, X, C, S, m![{ Lead }, K]>,
    visible: DmTensorView<'_, i32, X, C, S, m![{ Lead }, K]>,
) -> DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]> {
    const {
        assert!(DIVISOR != 0);
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    const { assert!(<m![{ Lead }, Q]>::SIZE.is_multiple_of(8)) };
    let q_bc: DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> =
        Contramap::<_, Turn<m![1], m![{ Lead }, Q], m![K], Main>>::new().forward(device, q_pos);
    let k_bc: DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> =
        Map::<DmTensor<i32, _, _, _, _>>::on(Main, |x| x).forward(device, k_pos);
    let v_bc: DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> =
        Map::<DmTensor<i32, _, _, _, _>>::on(Main, |x| x).forward(device, visible);
    let diff = ZipWith::<
        DmTensor<i32, _, _, _, m![{ Lead }, Q, K]>,
        Interleave<m![{ Lead }, Q, K / 8]>,
    >::words(Main, |pair, ()| pair.zip_sub())
    .forward(device, (q_bc.view(), k_bc.view(), ()));
    let q_ok = mask_where(device, q_bc.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let k_ok = mask_where(device, k_bc.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let c_ok = mask_where(device, diff.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let v_ok = mask_where(device, v_bc.view(), Cmp::Equal(0i32), BIT0_ZERO, -1i32);
    let qk_ok = bit_and(device, q_ok.view(), k_ok.view());
    let cv_ok = bit_and(device, c_ok.view(), v_ok.view());
    let keep = bit_and(device, qk_ok.view(), cv_ok.view());
    let neg_inf = mask_where(
        device,
        keep.view(),
        Cmp::Equal(0i32),
        BIT0_ONE,
        f32::NEG_INFINITY.to_bits() as i32,
    );
    let scaled = ZipWith::<DmTensor<f32, _, _, _, m![{ Lead }, Q, K]>>::eights(Main, |x, ()| {
        x.plain()
            .narrow()
            .div(const { f32::from_bits(DIVISOR as u32) })
            .widen()
    })
    .forward(device, (dots, ()));
    // SAFETY: `i32` and `f32` share identical 4-byte layout for bitwise selection.
    let keep_f32: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]> =
        unsafe { keep.view().reinterpret() };
    let neg_inf_f32: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]> =
        unsafe { neg_inf.view().reinterpret() };
    let masked = ZipWith::<
        DmTensor<f32, _, _, _, m![{ Lead }, Q, K]>,
        Interleave<m![{ Lead }, Q, K / 8]>,
    >::eights(Main, |pair, ()| pair.zip_and())
    .forward(device, (scaled.view(), keep_f32, ()));
    ZipWith::<DmTensor<bf16, _, _, _, _>, Interleave<m![{ Lead }, Q, K / 8]>>::eights(
        Main,
        |pair, ()| pair.zip_or(),
    )
    .forward(device, (masked.view(), neg_inf_f32, ()))
}
