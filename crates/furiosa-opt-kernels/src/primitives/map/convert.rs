//! [`Map::cast`]: every value rounded by the cast engine, past no stage of the vector engine.

use furiosa_opt_std::prelude::*;

use super::{Converted, Map};
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Alone, Call, Order, Packets, Sink};
use crate::tensor::layout::Packet as Flit;
use crate::tensor::scalar::Code;

impl<'a, const T: Tu, Args, K, R, In, Out, X, C, S, Source, Elem, Time, Packet, Kept, Wide, Fetch>
    Command<Args>
    for Map<DmTensor<Out, X, C, S, Elem>, Converted<Packets<Time, Packet, Kept, Wide, Fetch>>, T>
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    In: MaterializableScalar + FetchCast<f32>,
    Out: Code,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        let stream = device
            .tu::<T>()
            .begin(input)
            .fetch::<
                <Packets<Time, Packet, Kept, Wide, Fetch> as Order<In>>::FetchTime,
                <Packets<Time, Packet, Kept, Wide, Fetch> as Order<In>>::Fetch,
            >()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>();
        Out::round::<_, _, _, _, _, _, _, m![{ Packet } # ({ Symbol<Flit<Out>> })]>(stream)
            .commit_trim::<Kept>()
            .commit_to(sink)
    }
}
