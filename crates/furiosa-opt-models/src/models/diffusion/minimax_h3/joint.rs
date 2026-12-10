//! Live execution of the checkpoint-named joint attention tree.
//!
//! The family connects existing numerical operations without changing their arithmetic or
//! weight ownership. Request preparation bounds text capacity and derives all consumer plans
//! together; the context binds those readers to the matching positions and visibility.

use super::embeddings::{Chips, EPSILON};
use super::packing::{PARTS, ROW_BLOCK};
use super::request::{BlockCall, Prefix, Transfers};
use super::transformer::{Heads, LiveNormalizedQkv, Rotated, SCALE};
use crate::load::Named;
use crate::modules::attention::{Full, NormalizedQkv};
use crate::modules::parallel::Exchanged;
use crate::ops::attention::{
    Attention, flash,
    full::{HeadNorm, PackKeys},
};
use crate::ops::collective::Pieces;
use crate::ops::linear::Linear;
use crate::ops::rotary::{Rotary, Rotation};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::axis::Rows;
use crate::tensor::form::grouped::{Grouped, Layout};
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::parallel::{Parallel, Part};
use crate::tensor::scalar::F32;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use std::{borrow::Borrow, marker::PhantomData};

use exchange::ExchangedPrefix;

mod exchange;

impl<'i, 'p, 'e, 'c, 'a, 's, R, K, W, A, Proj, ProjState, NormWeight, NormEps, OutStorage>
    Module<
        &'i Live<Local<R, W>, R>,
        (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        &'s mut ((ProjState, (), ()), ()),
    >
    for Full<
        LiveNormalizedQkv<
            NormalizedQkv<
                Proj,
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
    Proj: for<'x, 'v> Module<
            &'v BlockPrefix<&'x Local<R, W>, R, Rows<ROW_BLOCK>>,
            (),
            &'s mut ProjState,
            Output = Live<(Split<R, A>, Split<R, A>, Split<R, A>), Joined<R>>,
        >,
    NormWeight: Borrow<HbmTensor<f32, Chips, m![{ Symbol<flash::Head> }]>>,
    NormEps: Borrow<HbmTensor<f32, Chips, m![1]>>,
    OutStorage: Borrow<HbmTensor<bf16, Chips, Layout<A, W>>>,
{
    type Output = Live<Local<R, W>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (prefix, context): (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        ((proj_state, _, _), output_state): &'s mut ((ProjState, (), ()), ()),
        input: &'i Live<Local<R, W>, R>,
    ) -> Self::Output {
        const {
            assert!(
                (PARTS * ROW_BLOCK).is_multiple_of(
                    crate::ops::attention::full::heads::Block::<
                        Joined<R>,
                        Part<A, PARTS>,
                        flash::Head,
                    >::SIZE
                )
            );
            assert!((PARTS * ROW_BLOCK).is_multiple_of(
                crate::ops::attention::full::heads::tiles::Strip::<Part<A, PARTS>, flash::Head>::SIZE
            ));
        }
        let projected =
            self.qkv
                .0
                .projection
                .forward(device, (), proj_state, &prefix.with(input.value()));
        let rows = projected.with(());
        let (raw_query, raw_key, value) = projected.into_value();
        let q_norm = self
            .qkv
            .0
            .query_norm
            .0
            .strip_normalize::<Part<A, PARTS>>(device);
        let k_norm = self
            .qkv
            .0
            .key_norm
            .0
            .strip_normalize::<Part<A, PARTS>>(device);
        let mut query: Split<R, A> = HbmTensor::new();
        let mut key: Split<R, A> = HbmTensor::new();
        Rotary::<flash::Head, flash::Head, bf16, Chips>::new().norm_and_rotate_live(
            device,
            rows.with((&raw_query, &raw_key)),
            (&q_norm, &k_norm),
            context.rotation,
            (&mut query, &mut key),
        );
        drop((raw_query, raw_key));
        let pack = PackKeys::<K>::default();
        let keys = Op::forward(&pack, device, (rows.with(&key), context.call.keys()));
        let values = Op::forward(&pack, device, (rows.with(&value), context.call.keys()));
        // SAFETY: the contiguous local attended width is pairs of consecutive 128-wide heads.
        // Splitting only that axis preserves the compact row order and allocation capacity.
        let query: flash::Queries<Joined<R>, flash::HeadPairs<Part<A, PARTS>>, Chips> =
            unsafe { query.reshape() };
        let attended = Op::forward(
            &self.attend,
            device,
            (
                rows.with(&query),
                &keys,
                &values,
                (context.visible, context.call.key_count()),
            ),
        );
        // SAFETY: inverse of the query view above; every row's head pairs remain consecutive.
        let attended: Split<R, A> = unsafe { attended.into_value().reshape() };
        let input = context.call.prefix_plan().with(&attended);
        ExchangedPrefix::<_, Transfers, PARTS>::new(&self.output.0).forward(
            device,
            (),
            output_state,
            &input,
        )
    }
}

/// Readers for one request, decoded once before the layer stack. Positions describe the compact
/// joined query order, including initialized work padding; visibility describes the packed valid
/// key prefix. All three operands must come from the same prepared request. The tensor's Live
/// interval must start at zero and equal `call.prefix()`; the surrounding adaptive block and
/// its branches retain that interval. Allocation tails are never part of initialized work.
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
}

type Local<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
type Joined<R> = Pieces<R, PARTS>;
type Split<R, A> = Local<Joined<R>, Part<A, PARTS>>;
