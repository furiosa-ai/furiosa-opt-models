//! Live execution of the checkpoint-named joint attention tree, delegating execution order to
//! `@generated` and shared schedule adapters.

use super::embeddings::{Chips, EPSILON};
use super::packing::{PARTS, ROW_BLOCK};
use super::request::{BlockCall, Prefix};
use super::transformer::{Heads, LiveNormalizedQkv, Rotated, SCALE};
use crate::load::Named;
use crate::modules::attention::{Full, NormalizedQkv};
use crate::modules::parallel::{Exchanged, Gathered};
use crate::ops::attention::{
    Attention, flash,
    full::{self, HeadNorm, QkvSource},
};
use crate::ops::collective::{AllGather, GatherTile, InTiles, Pieces, Tiled};
use crate::ops::linear::Linear;
use crate::ops::rotary::Rotation;
use crate::schedule::diffusion::minimax_h3::{
    Condition, JointBlock, JointHidden, JointState, LocalRows, Spans, forward_joint_attention,
};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::axis::Rows;
use crate::tensor::form::grouped::{Grouped, Layout};
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::memory::Hbm;
use crate::tensor::parallel::{Parallel, Part};
use crate::tensor::scalar::F32;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use std::{borrow::Borrow, marker::PhantomData};

mod exchange;

impl<
    'i,
    'p,
    'e,
    'c,
    'a,
    's,
    R,
    K,
    W,
    A,
    QkvStorage,
    NormWeight,
    NormEps,
    OutStorage,
    const T: usize,
    const TILE_COUNT: usize,
    const HEAD: usize,
>
    Module<
        &'i Live<Local<R, W>, R>,
        (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        &'s mut (((), (), ()), ()),
    >
    for Full<
        LiveNormalizedQkv<
            NormalizedQkv<
                Named<
                    "qkv_proj",
                    Gathered<
                        full::Joined<
                            full::Projection<
                                Linear<
                                    W,
                                    full::Joint<Part<A, PARTS>>,
                                    Chips,
                                    Grouped<W, full::Joint<Part<A, PARTS>>, Chips, QkvStorage>,
                                >,
                                flash::Head,
                                Rotated,
                                { QkvSource::Sharded },
                            >,
                        >,
                        Parallel<PARTS>,
                        InTiles<T, TILE_COUNT, HEAD>,
                    >,
                >,
                Named<
                    "q_norm",
                    HeadNorm<flash::Head, Chips, NormWeight, NormEps, EPSILON, Rotated>,
                >,
                Named<
                    "k_norm",
                    HeadNorm<flash::Head, Chips, NormWeight, NormEps, EPSILON, Rotated>,
                >,
            >,
        >,
        Attention<
            PhantomData<Heads<Part<A, PARTS>>>,
            F32<SCALE>,
            { Strategy::Items },
            { Flash::FixedBase },
        >,
        Named<
            "out_proj",
            Exchanged<Linear<A, W, Chips, Grouped<A, W, Chips, OutStorage>>, Parallel<PARTS>>,
        >,
    >
where
    R: AxisName,
    K: AxisName,
    W: AxisName,
    A: AxisName,
    QkvStorage: Borrow<HbmTensor<bf16, Chips, Layout<W, full::Joint<Part<A, PARTS>>>>>,
    AllGather<Parallel<PARTS>, InTiles<T, TILE_COUNT, HEAD>>: for<'x, 'v> Op<
            &'v BlockPrefix<&'x Local<R, W>, R, Rows<ROW_BLOCK>>,
            Output = BlockPrefix<
                Tiled<GatherTile<bf16, PARTS, W, T>, Joined<R>, PARTS, T, TILE_COUNT, HEAD>,
                R,
                Rows<ROW_BLOCK>,
            >,
        >,
    NormWeight: Borrow<HbmTensor<f32, Chips, m![{ Symbol<flash::Head> }]>>,
    NormEps: Borrow<HbmTensor<f32, Chips, m![1]>>,
    OutStorage: Borrow<HbmTensor<bf16, Chips, Layout<A, W>>>,
{
    type Output = Live<Local<R, W>, R>;

    fn forward(
        &self,
        device: &mut Device,
        env: (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        state: &'s mut (((), (), ()), ()),
        input: &'i Live<Local<R, W>, R>,
    ) -> Self::Output {
        forward_joint_attention(self, device, env, state, input)
    }
}

/// Readers for one request, decoded once before the layer stack.
pub struct Context<'c, 'a, R: AxisName, K: AxisName> {
    call: &'c BlockCall<'a, R, K>,
    rotation: &'c Rotation<flash::Head, Chips, Joined<R>>,
    visible: &'c flash::Visible<K, Chips>,
}

impl<'c, 'a, R: AxisName, K: AxisName> Context<'c, 'a, R, K> {
    pub fn new(
        call: &'c BlockCall<'a, R, K>,
        rotation: &'c Rotation<flash::Head, Chips, Joined<R>>,
        visible: &'c flash::Visible<K, Chips>,
    ) -> Self {
        Self {
            call,
            rotation,
            visible,
        }
    }

    /// The same prefix drives both the attention and the feed-forward branches.
    pub fn environment(&self) -> (&Prefix<R>, &Self) {
        (self.call.prefix(), self)
    }

    pub(crate) fn call(&self) -> &'c BlockCall<'a, R, K> {
        self.call
    }

    pub(crate) fn rotation(&self) -> &'c Rotation<flash::Head, Chips, Joined<R>> {
        self.rotation
    }

    pub(crate) fn visible(&self) -> &'c flash::Visible<K, Chips> {
        self.visible
    }
}

type Local<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
type Joined<R> = Pieces<R, PARTS>;
type Split<R, A> = Local<Joined<R>, Part<A, PARTS>>;

/// Runs one MiniMax H3 joint block through the `furiosa-opt-core` `@generated` 11-stage schedule.
pub fn forward_joint_block(
    device: &mut Device,
    block: &super::denoiser::Block<&Hbm>,
    condition: &Condition,
    context: &Context<'_, '_, LocalRows, Spans>,
    hidden: impl Borrow<JointHidden>,
) -> JointHidden {
    let view = JointBlock::from_block(block);
    let mut state = JointState {
        call: context.call,
        rotation: context.rotation,
        visible: context.visible,
        condition,
    };
    crate::schedule::generated::minimax_h3_block::minimax_h3_joint_step(
        device,
        &view,
        &mut state,
        hidden.borrow(),
    )
}
