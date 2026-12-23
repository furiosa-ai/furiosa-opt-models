//! Pure `Main`-only VRF `Rotary` port rotating the `Rotated` prefix and preserving the suffix.

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::pointwise::add::Term;
use crate::ops::rotary::Rotary;
use crate::ops::transfer::{ConstMap, ConstMapping};

fn check_vrf_rotary<
    Head: AxisName,
    Rotated: AxisName,
    RowElem: ConstMapping,
    VrfE: ConstMapping,
>() {
    const {
        assert!(
            Rotated::SIZE >= 32 && Rotated::SIZE.is_multiple_of(32),
            "VRF Rotary requires Rotated >= 32 and divisible by 32"
        );
        assert!(
            Head::SIZE >= Rotated::SIZE && Head::SIZE.is_multiple_of(16),
            "VRF Rotary requires Head >= Rotated and divisible by 16"
        );
        let (vrf_rows, vrf_tail) = VrfE::MAP.split_inner(Rotated::SIZE);
        assert!(
            vrf_tail.eq(ConstMap::symbol::<Rotated>()),
            "VRF Rotary coefficient table must end with Rotated axis"
        );
        assert!(
            RowElem::MAP.contains_map(vrf_rows),
            "VRF Rotary coefficient leading axes must be contained in input RowElem"
        );
    }
}

fn copy_half_dup<Head: AxisName, Rotated: AxisName, Chips: M, C: M, S: M, RowElem: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, bf16, Chips, C, S, m![{ RowElem }, Head]>,
    src_base: usize,
) -> DmTensor<f32, Chips, C, S, m![{ RowElem }, Rotated]> {
    let half_chunks = const { Rotated::SIZE / 32 };
    let mut dup: DmTensor<f32, Chips, C, S, m![{ RowElem }, Rotated]> = DmTensor::new();
    for c in 0..half_chunks {
        let src = input
            .clone()
            .tile::<m![Head / 16], 1, m![{ RowElem }, Head / 16 = 1 # (Head / 16), Head % 16]>(
                src_base + c,
            );
        let chunk: DmTensor<f32, Chips, C, S, m![{ RowElem }, Head % 16]> = main
            .begin(src)
            .fetch::<m![{ RowElem }, Head % 16 / 8], m![Head % 16 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ RowElem }, Head % 16 / 8], m![Head % 16 % 8]>()
            .commit_trim::<m![Head % 16 % 8]>()
            .commit();
        // SAFETY: both `Head % 16` and `Rotated % 16` are contiguous 16-element chunks per row.
        let rot_chunk = unsafe {
            chunk
                .view()
                .reshape::<Chips, C, S, m![{ RowElem }, Rotated % 16]>()
        };
        for rep in 0..2usize {
            let dst_c = c + rep * half_chunks;
            let dst = dup.view_mut().tile::<
                m![Rotated / 16],
                1,
                m![{ RowElem }, Rotated / 16 = 1 #{!} (Rotated / 16), Rotated % 16],
            >(dst_c);
            main.begin(rot_chunk.clone())
                .fetch::<m![{ RowElem }, Rotated % 16 / 8], m![Rotated % 16 % 8]>()
                .collect::<m![{ RowElem }, Rotated % 16 / 8], m![Rotated % 16 % 8]>()
                .commit_trim::<m![Rotated % 16 % 8]>()
                .commit_view(dst);
        }
    }
    dup
}

fn rotate_vrf_nd<
    Head: AxisName,
    Rotated: AxisName,
    Chips: M,
    C: M,
    S: M,
    RowElem: ConstMapping + 'static,
    VrfE: ConstMapping + 'static,
>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, bf16, Chips, C, S, m![{ RowElem }, Head]>,
    low: &VrfTensor<f32, Chips, C, S, VrfE>,
    high: &VrfTensor<f32, Chips, C, S, VrfE>,
) -> DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]> {
    check_vrf_rotary::<Head, Rotated, RowElem, VrfE>();
    let half_chunks = const { Rotated::SIZE / 32 };
    let x_low = copy_half_dup::<Head, Rotated, _, _, _, _>(main, input.clone(), 0);
    let x_high = copy_half_dup::<Head, Rotated, _, _, _, _>(main, input.clone(), half_chunks);
    let rot_bf16: DmTensor<bf16, Chips, C, S, m![{ RowElem }, Rotated]> = main
        .begin_interleaved::<Term, _, _, _, _, _>(x_low.view(), x_high.view())
        .fetch::<m![{ RowElem }, Rotated / 8, Term], m![Rotated % 8]>()
        .collect::<m![{ RowElem }, Rotated / 8, Term], m![Rotated % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ RowElem }, Rotated / 8]>()
        .vector_narrow_split::<m![{ RowElem }, Rotated / 4], m![Rotated % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), low, ())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), high)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![{ RowElem }, Rotated / 8], m![Rotated % 8]>()
        .vector_final()
        .cast::<bf16, m![Rotated % 8 # 16]>()
        .commit_trim::<m![Rotated % 8]>()
        .commit();
    let mut out: DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]> = main
        .begin(input)
        .fetch::<m![{ RowElem }, Head / 16], m![Head % 16]>()
        .collect::<m![{ RowElem }, Head / 16], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit();
    for c in 0..const { Rotated::SIZE / 16 } {
        let src = rot_bf16.view().tile::<
            m![Rotated / 16],
            1,
            m![{ RowElem }, Rotated / 16 = 1 # (Rotated / 16), Rotated % 16],
        >(c);
        let chunk: DmTensor<bf16, Chips, C, S, m![{ RowElem }, Rotated % 16]> = main
            .begin(src)
            .fetch::<m![{ RowElem }], m![Rotated % 16]>()
            .collect::<m![{ RowElem }], m![Rotated % 16]>()
            .commit_trim::<m![Rotated % 16]>()
            .commit();
        // SAFETY: both `Rotated % 16` and `Head % 16` are contiguous 16-element chunks per row.
        let head_chunk = unsafe {
            chunk
                .view()
                .reshape::<Chips, C, S, m![{ RowElem }, Head % 16]>()
        };
        let dst = out
            .view_mut()
            .tile::<m![Head / 16], 1, m![{ RowElem }, Head / 16 = 1 #{!} (Head / 16), Head % 16]>(
                c,
            );
        main.begin(head_chunk)
            .fetch::<m![{ RowElem }], m![Head % 16]>()
            .collect::<m![{ RowElem }], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit_view(dst);
    }
    out
}

/// Pure `Main`-only rotary port over borrowed VRF `(low, high)` coefficient tables.
impl<
    'a,
    'b,
    'c,
    Head: AxisName,
    Rotated: AxisName,
    Chips: M,
    C: M,
    S: M,
    Elem: ConstMapping + 'static,
    VrfE: ConstMapping + 'static,
>
    Op<(
        &'a DmTensor<bf16, Chips, C, S, Elem>,
        &'b VrfTensor<f32, Chips, C, S, VrfE>,
        &'c VrfTensor<f32, Chips, C, S, VrfE>,
    )> for Rotary<Head, Rotated, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, low, high): (
            &'a DmTensor<bf16, Chips, C, S, Elem>,
            &'b VrfTensor<f32, Chips, C, S, VrfE>,
            &'c VrfTensor<f32, Chips, C, S, VrfE>,
        ),
    ) -> Self::Output {
        type Rows<E, H> = m![{ E } / H];
        const {
            let (rows, tail) = Elem::MAP.split_inner(Head::SIZE);
            assert!(
                tail.eq(ConstMap::symbol::<Head>()),
                "VRF Rotary input must end with Head axis"
            );
            assert!(
                Elem::MAP.eq(rows.concat(ConstMap::symbol::<Head>())),
                "VRF Rotary input must factor cleanly into [Rows, Head]"
            );
        }
        // SAFETY: re-associating `[Rows, Head]` preserves slice ownership and element order.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, C, S, m![{ Rows<Elem, Head> }, Head]>()
        };
        let out = rotate_vrf_nd::<Head, Rotated, _, _, _, Rows<Elem, Head>, VrfE>(
            &mut device.main,
            view,
            low,
            high,
        );
        // SAFETY: inverse of the `[Rows, Head]` re-association above.
        unsafe { out.reshape() }
    }
}
