//! Live execution of the checkpoint-named joint attention tree.
//!
//! The family connects existing numerical operations without changing their arithmetic or
//! weight ownership. Request preparation bounds text capacity and derives all consumer plans
//! together; the context binds those readers to the matching positions and visibility.

use super::embeddings::Chips;
use super::packing::{PARTS, ROW_BLOCK};
use super::request::{BlockCall, Prefix, Transfers};
use super::transformer::{Heads, SCALE};
use crate::Module;
use crate::modules::attention::Full;
use crate::modules::generic::Named;
use crate::modules::parallel::Exchanged;
use crate::ops::functional::attention::full::PackKeys;
use crate::ops::functional::attention::{Attention, Flash, Strategy, flash};
use crate::ops::functional::linear::Linear;
use crate::ops::functional::linear::collective::Pieces;
use crate::ops::functional::linear::grouped::{Grouped, Layout};
use crate::ops::functional::rotary::{Rotary, Rotation};
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::memory::Memory;
use crate::tensor::parallel::{Parallel, Part};
use crate::tensor::scalar::F32;
use exchange::ExchangedPrefix;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;

mod exchange;

impl<'i, 'p, 'e, 'c, 'a, R, K, W, A, Qkv, X>
    Module<(
        &'i Live<Local<R, W>, R>,
        (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
    )>
    for Full<
        Qkv,
        Attention<
            PhantomData<Heads<Part<A, PARTS>>>,
            F32<SCALE>,
            { Strategy::Items },
            { Flash::SinglePass },
        >,
        Named<"out_proj", Exchanged<Linear<A, W, Chips, Grouped<A, W, Chips, X>>, Parallel<PARTS>>>,
    >
where
    R: AxisName,
    K: AxisName,
    W: AxisName,
    A: AxisName,
    X: Memory,
    X::Tensor<bf16, Chips, Layout<A, W>>: Borrow<HbmTensor<bf16, Chips, Layout<A, W>>>,
    Qkv: for<'x, 'v> Module<
            &'v BlockPrefix<&'x Local<R, W>, R, Rows<ROW_BLOCK>>,
            Output = Live<(Split<R, A>, Split<R, A>, Split<R, A>), Joined<R>>,
        >,
{
    type Output = Live<Local<R, W>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, (prefix, context)): (
            &'i Live<Local<R, W>, R>,
            (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
        ),
    ) -> Self::Output {
        const {
            // Packed projection initializes only joined work. Both following tiled consumers
            // must end on that boundary, rather than read an uninitialized allocation suffix.
            assert!((PARTS * ROW_BLOCK).is_multiple_of(
                crate::ops::functional::attention::full::heads::Block::<
                    Joined<R>,
                    Part<A, PARTS>,
                    flash::Head,
                >::SIZE
            ));
            assert!((PARTS * ROW_BLOCK).is_multiple_of(
                crate::ops::functional::attention::full::heads::tiles::Strip::<
                    Part<A, PARTS>,
                    flash::Head,
                >::SIZE
            ));
        }
        let projected = self.qkv.forward(device, &prefix.with(input.value()));
        let rows = projected.with(());
        let (query, key, value) = projected.into_value();
        let rotated = Rotary::<flash::Head, flash::Head, bf16, Chips>::new()
            .forward(device, (rows.with((&query, &key)), context.rotation));
        let (query, key) = rotated.into_value();
        let pack = PackKeys::<K>::default();
        let keys = pack.forward(device, (rows.with(&key), context.call.keys()));
        let values = pack.forward(device, (rows.with(&value), context.call.keys()));
        // SAFETY: the contiguous local attended width is pairs of consecutive 128-wide heads.
        // Splitting only that axis preserves the compact row order and allocation capacity.
        let query: flash::Queries<Joined<R>, flash::HeadPairs<Part<A, PARTS>>, Chips> =
            unsafe { query.reshape() };
        let attended = self.attend.forward(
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
        ExchangedPrefix::<_, Transfers, PARTS>::new(&self.output.0).forward(device, &input)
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

impl<R: AxisName, K: AxisName> fmt::Debug for Context<'_, '_, R, K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Context")
            .field("call", &self.call)
            .finish_non_exhaustive()
    }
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
