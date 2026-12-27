use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;

/// The rows of a table that a tensor of byte offsets names at run time, one after another in `Dst`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct FlatMap<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> FlatMap<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, D: MaterializableScalar, X: M, Rows: M, Width: AxisName, Index: M, C: M, S: M, E: M>
    Module<(
        &'a HbmTensor<D, X, m![{ Rows }, Width]>,
        &'a HbmTensor<i32, X, Index>,
    )> for FlatMap<DmTensor<D, X, C, S, E>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets): (
            &'a HbmTensor<D, X, m![{ Rows }, Width]>,
            &'a HbmTensor<i32, X, Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Rows, m![Width]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}
