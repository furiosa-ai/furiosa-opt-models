//! Live execution of the checkpoint-named joint attention tree.
//!
//! The family connects existing numerical operations without changing their arithmetic or
//! weight ownership. Request preparation bounds text capacity and derives all consumer plans
//! together; the context binds those readers to the matching positions and visibility.

use super::embeddings::Chips;
use super::packing::{PARTS, ROW_BLOCK};
use super::request::{BlockCall, KeyInputs, Prefix, Transfers};
use crate::load::Named;
use crate::modules::attention::{Full, NormalizedQkv};
use crate::modules::parallel::Exchanged;
use crate::ops::attention::{flash, full};
use crate::ops::collective::Pieces;
use crate::ops::rotary::{PackRotated, Rotary, Rotation};
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::parallel::{Parallel, Part};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

use exchange::ExchangedPrefix;

mod exchange;

type Tokens<K, A> = flash::Tokens<K, flash::HeadPairs<Part<A, PARTS>>, Chips>;
type Queries<R, A> = flash::Queries<Joined<R>, flash::HeadPairs<Part<A, PARTS>>, Chips>;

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
    Projection,
    QueryNorm,
    KeyNorm,
    Attend,
    Out,
    ProjectionState,
    QueryNormState,
    KeyNormState,
    OutState,
    const OUT: &'static str,
>
    Module<
        &'i Live<Local<R, W>, R>,
        (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        &'s mut ((ProjectionState, QueryNormState, KeyNormState), OutState),
    >
    for Full<
        NormalizedQkv<Projection, QueryNorm, KeyNorm>,
        Attend,
        Named<OUT, Exchanged<Out, Parallel<PARTS>>>,
    >
where
    R: AxisName,
    K: AxisName,
    W: AxisName,
    A: AxisName,
    Projection: for<'x, 'v> Module<
            full::PackedValues<
                &'v BlockPrefix<&'x Local<R, W>, R, Rows<ROW_BLOCK>>,
                &'a KeyInputs<R, K>,
            >,
            (),
            &'s mut ProjectionState,
            Output = Live<(Split<R, A>, Split<R, A>, Tokens<K, A>), Joined<R>>,
        >,
    QueryNorm: Module<
            full::StageNorm<Part<A, PARTS>>,
            (),
            &'s mut QueryNormState,
            Output = full::heads::tiles::Normalize<Part<A, PARTS>, flash::Head, Chips>,
        >,
    KeyNorm: Module<
            full::StageNorm<Part<A, PARTS>>,
            (),
            &'s mut KeyNormState,
            Output = full::heads::tiles::Normalize<Part<A, PARTS>, flash::Head, Chips>,
        >,
    Attend: for<'b, 'd> Module<
            (
                Live<&'b Queries<R, A>, Joined<R>>,
                &'b Tokens<K, A>,
                &'b Tokens<K, A>,
                (&'c flash::Visible<K, Chips>, &'c flash::KeyCount<K, Chips>),
            ),
            (),
            &'d mut (),
            Output = Live<Queries<R, A>, Joined<R>>,
        >,
    Out: for<'x, 'v> Module<
            &'v BlockPrefix<&'x Local<R, A>, R, Rows<ROW_BLOCK>>,
            (),
            &'s mut OutState,
            Output = Live<Local<R, W>, R>,
        >,
{
    type Output = Live<Local<R, W>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (prefix, context): (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        ((projection_state, query_norm_state, key_norm_state), output_state): &'s mut (
            (ProjectionState, QueryNormState, KeyNormState),
            OutState,
        ),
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
        let projected = self.qkv.projection.forward(
            &mut *device,
            (),
            projection_state,
            full::PackedValues(&prefix.with(input.value()), context.call.key_inputs()),
        );
        let rows = projected.with(());
        let (raw_query, raw_key, values) = projected.into_value();
        let mut query: Split<R, A> = HbmTensor::new();
        let mut key: Split<R, A> = HbmTensor::new();
        let mut keys: Tokens<K, A> = HbmTensor::new();
        let query_norm =
            self.qkv
                .query_norm
                .forward(&mut *device, (), query_norm_state, full::StageNorm::new());
        let key_norm =
            self.qkv
                .key_norm
                .forward(&mut *device, (), key_norm_state, full::StageNorm::new());
        Op::forward(
            &Rotary::<flash::Head, flash::Head, bf16, Chips>::new(),
            device,
            PackRotated {
                rows: rows.with((&raw_query, &raw_key)),
                norms: (&query_norm, &key_norm),
                rotation: context.rotation,
                inputs: context.call.key_inputs(),
                output: (&mut query, &mut key, &mut keys),
            },
        );
        drop((query_norm, key_norm, raw_query, raw_key, key));
        // SAFETY: the contiguous local attended width is pairs of consecutive 128-wide heads.
        // Splitting only that axis preserves the compact row order and allocation capacity.
        let query: Queries<R, A> = unsafe { query.reshape() };
        let attended = self.attend.forward(
            &mut *device,
            (),
            &mut (),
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
