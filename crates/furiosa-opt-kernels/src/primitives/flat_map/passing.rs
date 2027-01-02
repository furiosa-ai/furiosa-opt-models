//! The values of a stream that a guard lets pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Command, FlatMap};
use crate::primitives::hardware::ve::Order;

/// Every value of a stream gives itself or nothing: those that pass lie one after another at the
/// front of the destination, in `Rows` packets of `Kept`. A pass of `Main` reads the source in
/// `Order`.
///
/// `flat_map::<Dst, Passing<Order, m![Slot / 8], m![Slot % 8]>, _>(device, (keys, (tests, guard),
/// place))`
pub(crate) struct Passing<Order, Rows, Kept>(PhantomData<fn() -> (Order, Rows, Kept)>);

/// Those whose tags under four comparisons match the guard. The rest of the place keeps its values.
impl<'a, 'b, X: M, C: M, S: M, Source: M, Elem: M, O: Order<i32>, Rows: M, Kept: M>
    Command<(
        DmTensorView<'a, i32, X, C, S, Source>,
        ([Cmp<i32>; 4], TagGuard),
        DmTensorViewMut<'b, i32, X, C, S, Elem>,
    )> for FlatMap<DmTensor<i32, X, C, S, Elem>, Passing<O, Rows, Kept>>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (input, (tests, guard), place): (
            DmTensorView<'a, i32, X, C, S, Source>,
            ([Cmp<i32>; 4], TagGuard),
            DmTensorViewMut<'b, i32, X, C, S, Elem>,
        ),
    ) {
        device
            .main
            .begin(input)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison(tests))
            .vector_filter::<Rows>(guard)
            .vector_final()
            .commit_trim::<Kept>()
            .commit_view(place);
    }
}
