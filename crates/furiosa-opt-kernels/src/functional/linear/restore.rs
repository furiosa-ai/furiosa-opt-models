//! NVFP4 coefficients restored to the BF16 values a contraction multiplies.

use crate::primitives::order::{Lanes as _, Looked, Packets};
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::{dm, layout::Flat, prelude::*, view};
use core::marker::PhantomData;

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
            > crate::primitives::hardware::engine::VRF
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

/// The codes one pass restores.
type Values<E> = m![{ Codes<E> } % ({ Window<E> })];

/// Codes and their block scales, of a slice of `C` clusters by `S` slices.
pub struct Operands<'c, 's, X: M, C: M, S: M, E: M, B: M> {
    pub codes: DmTensorView<'c, f4e2m1, X, C, S, E>,
    pub scales: DmTensorView<'s, f8e4m3, X, C, S, B>,
}

impl<X: M, C: M, S: Cells, E: Cells, B: Cells> Operands<'_, '_, X, C, S, E, B> {
    /// `code * block scale * factor` of E2M1 codes, the E4M3 scales of their 16-feature blocks and one
    /// tensor scale, in FP32 and rounded once. Each slice holds whole blocks, whose scales pass through
    /// a register.
    #[inline(always)]
    pub fn restore(
        self,
        device: &mut Device,
        factor: &VrfTensor<f32, X, C, S, m![1 # 8]>,
    ) -> DmTensor<bf16, X, C, S, E> {
        let Self { codes, scales } = self;
        const {
            assert!(
                E::SIZE == B::SIZE * BLOCK,
                "restore takes one scale for each 16 codes of a slice"
            );
        }
        type Tile<E> = m![{ Codes<E> } / ({ Window<E> })];
        type Scales<E> = m![{ Values<E> } / 16];
        let codes =
            view::relabel::<DmTensorView<_, X, C, S, m![{ Tile<E> }, { Values<E> }]>, _>(codes);
        let scales =
            view::relabel::<DmTensorView<_, X, C, S, m![{ Tile<E> }, { Scales<E> }]>, _>(scales);
        let mut restored: DmTensor<bf16, X, C, S, m![{ Tile<E> }, { Values<E> }]> = dm();
        #[unroll]
        for tile in 0..<Tile<E> as M>::SIZE {
            let scales: VrfTensor<f32, X, C, S, Scales<E>> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    view::tile::<Tile<E>, 1, m![{ Tile<E> } = 1 # ({ Tile<E> }), { Scales<E> }], _>(
                        scales.clone(),
                        tile,
                    ),
                );
            map(
                &mut *device,
                Map::<
                    DmTensor<bf16, _, _, _, m![1]>,
                    Looked<
                        f8e4m3,
                        Packets<
                            m![{ Values<E> } / 8],
                            m![{ Values<E> } % 8],
                            m![{ Values<E> } % 8],
                            m![{ Values<E> } / 32],
                            m![{ Values<E> } % 32],
                        >,
                    >,
                >::looked(|x| x.fp(|x| x.mul(&scales).mul1(factor))),
                (
                    view::tile::<Tile<E>, 1, m![{ Tile<E> } = 1 # ({ Tile<E> }), { Values<E> }], _>(
                        codes.clone(),
                        tile,
                    ),
                    view::tile::<
                        Tile<E>,
                        1,
                        m![{ Tile<E> } = 1 #{!} ({ Tile<E> }), { Values<E> }],
                        _,
                    >(restored.view_mut(), tile),
                ),
            );
        }
        view::relabel(restored)
    }
}
