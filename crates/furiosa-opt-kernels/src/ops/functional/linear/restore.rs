//! NVFP4 coefficients restored to the BF16 values a contraction multiplies.

use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::functional::linear::vector::{self, Scaled};
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Features under one block scale.
const BLOCK: usize = 16;

/// Lanes a tensor scale takes in the register.
const LANES: usize = 8;

type Codes<E> = Symbol<Flat<E>>;

/// Codes whose block scales and one tensor scale fit a register, as many as divide a slice's.
#[derive(Clone, Debug)]
struct Span<E>(PhantomData<fn() -> E>);

impl<E: M + 'static> AxisName for Span<E> {
    const NAME: Ident = Ident::new("Span");
    const SIZE: usize = {
        let mut tiles = 1;
        while (E::SIZE / tiles / BLOCK + LANES) * size_of::<f32>()
            > crate::ops::primitives::method::VRF
            || !E::SIZE.is_multiple_of(tiles * 8 * BLOCK)
        {
            tiles += 1;
            assert!(
                tiles <= E::SIZE,
                "a slice holds whole flits of block scales"
            );
        }
        E::SIZE / tiles
    };
}

type Window<E> = Symbol<Span<E>>;

/// `code * block scale` of E2M1 codes and the E4M3 scales of their 16-feature blocks, exact in
/// BF16; a tensor scale given beside them multiplies in FP32 before the one rounding. Each slice
/// holds whole blocks, whose scales pass through a register.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Restore<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Restore<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Codes, then their block scales, of a slice of `C` clusters by `S` slices.
type Operands<'c, 's, X, C, S, E, B> = (
    DmTensorView<'c, f4e2m1, X, C, S, E>,
    DmTensorView<'s, f8e4m3, X, C, S, B>,
);

impl<'c, 's, X: M, C: M, S: M, E: M + 'static, B: M> Module<Operands<'c, 's, X, C, S, E, B>>
    for Restore<DmTensor<bf16, X, C, S, E>>
{
    type Output = DmTensor<bf16, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        operands: Operands<'c, 's, X, C, S, E, B>,
    ) -> Self::Output {
        restore(device, operands, |values| values)
    }
}

impl<'c, 's, 'f, X: M, C: M, S: M, E: M + 'static, B: M>
    Module<(
        Operands<'c, 's, X, C, S, E, B>,
        &'f VrfTensor<f32, X, C, S, m![1 # 8]>,
    )> for Restore<DmTensor<bf16, X, C, S, E>>
{
    type Output = DmTensor<bf16, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (operands, factor): (
            Operands<'c, 's, X, C, S, E, B>,
            &'f VrfTensor<f32, X, C, S, m![1 # 8]>,
        ),
    ) -> Self::Output {
        restore(device, operands, |values| {
            values.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), factor)
        })
    }
}

/// The FP32 products of codes and block scales, before `tensor` and the rounding.
fn restore<X: M, C: M, S: M, E: M + 'static, B: M, Stage>(
    device: &mut Device,
    (codes, scales): Operands<'_, '_, X, C, S, E, B>,
    tensor: impl for<'l> Fn(
        Scaled<
            'l,
            { Tu::Main },
            stage::Fp,
            X,
            C,
            S,
            m![{ Codes<E> } % ({ Window<E> }) / 4],
            m![{ Codes<E> } % 4],
        >,
    ) -> Scaled<
        'l,
        { Tu::Main },
        Stage,
        X,
        C,
        S,
        m![{ Codes<E> } % ({ Window<E> }) / 4],
        m![{ Codes<E> } % 4],
    >,
) -> DmTensor<bf16, X, C, S, E>
where
    Stage: stage::Stage + stage::CanTransitionTo<stage::Widen>,
{
    const {
        assert!(
            E::SIZE == B::SIZE * BLOCK,
            "Restore takes one scale for each 16 codes of a slice"
        );
    }
    type Tile<E> = m![{ Codes<E> } / ({ Window<E> })];
    type Values<E> = m![{ Codes<E> } % ({ Window<E> })];
    type Scales<E> = m![{ Values<E> } / 16];
    // SAFETY: flattening keeps each slice's codes, whole blocks at a time, in order.
    let codes = unsafe { codes.reshape::<X, C, S, m![{ Tile<E> }, { Values<E> }]>() };
    // SAFETY: one scale for each of those blocks, in the same order.
    let scales = unsafe { scales.reshape::<X, C, S, m![{ Tile<E> }, { Scales<E> }]>() };
    let mut restored: DmTensor<bf16, X, C, S, m![{ Tile<E> }, { Values<E> }]> = DmTensor::new();
    #[unroll]
    for tile in 0..<Tile<E> as M>::SIZE {
        let scales: VrfTensor<f32, X, C, S, Scales<E>> =
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(
                device,
                scales
                    .clone()
                    .tile::<Tile<E>, 1, m![{ Tile<E> } = 1 # ({ Tile<E> }), { Scales<E> }]>(tile),
            );
        vector::restore::<m![{ Values<E> } / 8], m![{ Values<E> } % 8], _, _, _, _, _, _, _, _>(
            device
                .main
                .begin(
                    codes
                        .clone()
                        .tile::<Tile<E>, 1, m![{ Tile<E> } = 1 # ({ Tile<E> }), { Values<E> }]>(
                            tile,
                        ),
                )
                .fetch::<m![{ Values<E> } / 32], m![{ Values<E> } % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .fetch_cast::<f32>()
                .collect::<m![{ Values<E> } / 8], m![{ Values<E> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Values<E> } / 4], m![{ Codes<E> } % 4]>(),
            &scales,
            &tensor,
        )
        .commit_view(
            restored
                .view_mut()
                .tile::<Tile<E>, 1, m![{ Tile<E> } = 1 #{!} ({ Tile<E> }), { Values<E> }]>(tile),
        );
    }
    // SAFETY: inverse of the flattening above.
    unsafe { restored.reshape() }
}
