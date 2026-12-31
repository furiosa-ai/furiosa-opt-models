//! [`Map::cast`]: every value rounded by the cast engine, past no stage of the vector engine.

use furiosa_opt_std::prelude::*;

use super::Map;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Order, Sink};
use crate::tensor::layout::Packet as Flit;
use crate::tensor::scalar::Code;

impl<'a, const T: Tu, K, R, In, Out, X, C, S, Source, Elem, O>
    Command<(DmTensorView<'a, In, X, C, S, Source>, K)> for Map<DmTensor<Out, X, C, S, Elem>, O, T>
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    In: MaterializableScalar,
    Out: Code,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, (), T, Kept: M, Element: FetchCast<f32>, Position: CanApplyFetchCast>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let stream = O::fetch(device.tu::<T>().begin(source))
            .fetch_cast::<f32>()
            .collect::<O::Time, O::Packet>();
        let rounded =
            Out::round::<_, _, _, _, _, _, _, m![{ O::Packet } # ({ Symbol<Flit<Out>> })]>(stream);
        sink.commit(rounded.commit_trim::<O::Kept>())
    }
}
