//! Rows written by index.

use crate::Module;
use crate::functional::attention::table;
use crate::functional::attention::table::{Access, Length, Offsets};
use crate::functional::embedding::gather::RowStorage;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

mod blocks;
mod paged;

/// Write key and value rows to distinct physical byte offsets, bounded by the supplied count.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Scatter;

/// The offsets and count are owned or borrowed, so a count every layer shares stays one operand.
impl<
    Width: AxisName,
    Rows: AxisName,
    D: MaterializableScalar,
    O: Borrow<Offsets<Rows, Chips>>,
    L: Borrow<Length<Chips>>,
    Chips: M + 'static,
>
    Module<(
        &mut table::KeyValue<RowStorage<Width, D, Chips>>,
        &(O, L),
        (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (cache, (offsets, count), (keys, values)): (
            &mut table::KeyValue<RowStorage<Width, D, Chips>>,
            &(O, L),
            (
                &HbmTensor<D, Chips, m![Rows, Width]>,
                &HbmTensor<D, Chips, m![Rows, Width]>,
            ),
        ),
    ) {
        let (offsets, count): (&Offsets<Rows, Chips>, &Length<Chips>) =
            (offsets.borrow(), count.borrow());
        self.forward(&mut *device, (&mut cache.0, &offsets.0, count, keys));
        self.forward(device, (&mut cache.1, &offsets.1, count, values));
    }
}

impl<Width: AxisName, Rows: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut Access<Width, Rows, D, Chips>,
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows, Width]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (cache, keys, values): (
            &mut Access<Width, Rows, D, Chips>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
        ),
    ) {
        self.forward(device, (&mut cache.0, &cache.1, (keys, values)))
    }
}

impl<W: AxisName, N: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut (
            &mut table::KeyValue<RowStorage<W, D, Chips>>,
            &(Offsets<N, Chips>, Length<Chips>),
        ),
        &HbmTensor<D, Chips, m![N, W]>,
        &HbmTensor<D, Chips, m![N, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((cache, write), keys, values): (
            &mut (
                &mut table::KeyValue<RowStorage<W, D, Chips>>,
                &(Offsets<N, Chips>, Length<Chips>),
            ),
            &HbmTensor<D, Chips, m![N, W]>,
            &HbmTensor<D, Chips, m![N, W]>,
        ),
    ) {
        self.forward(device, (&mut **cache, *write, (keys, values)))
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &(Offsets<Q, Chips>, Length<Chips>),
        &HbmTensor<D, Chips, m![Q, W]>,
        &HbmTensor<D, Chips, m![Q, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (storage, write, keys, values): (
            &mut RowStorage<W, D, Chips>,
            &(Offsets<Q, Chips>, Length<Chips>),
            &HbmTensor<D, Chips, m![Q, W]>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    ) {
        self.forward(device, (storage, write, (keys, values)))
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &HbmTensor<i32, Chips, m![Q]>,
        &Length<Chips>,
        &HbmTensor<D, Chips, m![Q, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &mut RowStorage<W, D, Chips>,
            &HbmTensor<i32, Chips, m![Q]>,
            &Length<Chips>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    ) {
        todo!("NPU scatter of only the first count rows to distinct physical byte offsets")
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &(Offsets<Q, Chips>, Length<Chips>),
        (
            &HbmTensor<D, Chips, m![Q, W]>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (storage, (offsets, count), (keys, values)): (
            &mut RowStorage<W, D, Chips>,
            &(Offsets<Q, Chips>, Length<Chips>),
            (
                &HbmTensor<D, Chips, m![Q, W]>,
                &HbmTensor<D, Chips, m![Q, W]>,
            ),
        ),
    ) {
        self.forward(&mut *device, (&mut *storage, &offsets.0, count, keys));
        self.forward(device, (storage, &offsets.1, count, values));
    }
}
