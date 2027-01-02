//! Token embedding tables.

use crate::Module;
use crate::functional::activation;
use crate::functional::elementwise::{self, mul};
use crate::functional::embedding;
use crate::functional::embedding::{Ids, Vectors};
use crate::functional::linear;
use crate::functional::normalization::{self, Blocked, Spread};
use crate::functional::shape;
use crate::primitives::{Transport, contramap};
use crate::tensor::{
    Parameter,
    layout::{Packets, Single},
    live::Live,
    memory::Transfer,
    prelude::*,
    scalar::F32,
};
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Look up token features by token IDs.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Embedding<
    Vocabulary: AxisName,
    Hidden: AxisName,
    P: M = m![1],
    Table = Parameter<m![Vocabulary, Hidden], P>,
> {
    pub weight: Table,
    pub features: PhantomData<(Vocabulary, Hidden, P)>,
}

impl<Vocabulary: AxisName, Hidden: AxisName, P: M, Table> Embedding<Vocabulary, Hidden, P, Table> {
    pub const fn new(weight: Table) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }
}

/// Select the row of one token ID, at the byte offset of its row.
impl<Vocabulary: AxisName, Hidden: AxisName, P: M, Table> Module<&HbmTensor<i32, P, m![1]>>
    for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = HbmTensor<bf16, P, m![Hidden]>;

    fn forward(&self, device: &mut Device, id: &HbmTensor<i32, P, m![1]>) -> Self::Output {
        let stride = const { (Hidden::SIZE * bf16::BITS / 8) as i32 };
        let offset = mul(&mut *device, (id, stride));
        let offset = contramap::<HbmTensor<i32, P, m![Single]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &offset,
        );
        embedding::embedding(device, (&offset, self.weight.borrow()))
    }
}

impl<'x, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, Table, P: M + 'static>
    Module<&'x HbmTensor<i32, P, Packets<R>>> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = Vectors<Hidden, R, P>;

    fn forward(&self, device: &mut Device, ids: &'x HbmTensor<i32, P, Packets<R>>) -> Self::Output {
        embedding::embedding(device, (ids, self.weight.borrow()))
    }
}

/// The rows of a launch's tokens in the decoder's feature mapping, with the launch's live rows.
impl<'x, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, Table, P: M + 'static>
    Module<(&'x Ids<R, P>, Live<(), R>)> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = Live<Spread<Hidden, R, P>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (ids, tiles): (&'x Ids<R, P>, Live<(), R>),
    ) -> Self::Output {
        let rows = tiles.with(Module::forward(&self, &mut *device, ids));
        rows.reorder(device)
    }
}

/// The features of a launch's live tokens, written in the rows given.
impl<Vocabulary: AxisName, Hidden: AxisName, Capacity: AxisName, Table, P: M + 'static>
    Module<(
        &Ids<Capacity, P>,
        Live<(), Capacity>,
        &mut HbmTensor<bf16, P, Blocked<Hidden, Capacity>>,
    )> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        input: (
            &Ids<Capacity, P>,
            Live<(), Capacity>,
            &mut HbmTensor<bf16, P, Blocked<Hidden, Capacity>>,
        ),
    ) {
        embedding::embedding(device, (input, self.weight.borrow()))
    }
}

/// Host-looked-up n-gram Engram projection and per-stream gating weights.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Engram<Projection, GateWeight> {
    pub wkv: Projection,
    pub q_weight: GateWeight,
    pub k_weight: GateWeight,
}

impl<
    R: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    StreamHidden: AxisName,
    EngramInput: AxisName,
    EngramOutput: AxisName,
    RowsStreams: AxisName,
    C: M,
    Projection,
    const EPS: usize,
    const CLAMP: usize,
>
    Module<(
        &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        &HbmTensor<bf16, C, m![R, EngramInput]>,
        F32<EPS>,
        F32<CLAMP>,
        PhantomData<(StreamHidden, RowsStreams)>,
    )> for Engram<Projection, HbmTensor<bf16, C, m![Streams, Hidden]>>
where
    Projection: for<'x> Module<
            &'x HbmTensor<bf16, C, m![R, EngramInput]>,
            Output = HbmTensor<bf16, C, m![R, EngramOutput]>,
        >,
{
    type Output = HbmTensor<bf16, C, m![R, Streams, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, engram_rows, eps, clamp, _): (
            &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
            &HbmTensor<bf16, C, m![R, EngramInput]>,
            F32<EPS>,
            F32<CLAMP>,
            PhantomData<(StreamHidden, RowsStreams)>,
        ),
    ) -> Self::Output {
        const {
            assert!(StreamHidden::SIZE == Streams::SIZE * Hidden::SIZE);
            assert!(EngramOutput::SIZE == StreamHidden::SIZE + Hidden::SIZE);
            assert!(RowsStreams::SIZE == R::SIZE * Streams::SIZE);
        };
        let kv = self.wkv.forward(&mut *device, engram_rows);
        let (key_flat, value): (
            HbmTensor<bf16, C, m![R, StreamHidden]>,
            HbmTensor<bf16, C, m![R, Hidden]>,
        ) = shape::reshape(&mut *device, (&kv, PhantomData::<Hidden>));
        let h_rows: HbmTensor<bf16, C, m![RowsStreams, Hidden]> = shape::reshape(&mut *device, x);
        let h_f32: HbmTensor<f32, C, m![RowsStreams, Hidden]> =
            elementwise::cast(&mut *device, &h_rows);
        let h_norm_rows = normalization::rms_norm(&mut *device, (&h_f32, (), eps));
        let h_norm: HbmTensor<f32, C, m![R, Streams, Hidden]> =
            shape::reshape(&mut *device, h_norm_rows);

        let k_rows: HbmTensor<bf16, C, m![RowsStreams, Hidden]> =
            shape::reshape(&mut *device, key_flat);
        let k_f32: HbmTensor<f32, C, m![RowsStreams, Hidden]> =
            elementwise::cast(&mut *device, &k_rows);
        let k_norm_rows = normalization::rms_norm(&mut *device, (&k_f32, (), eps));
        let k_norm: HbmTensor<f32, C, m![R, Streams, Hidden]> =
            shape::reshape(&mut *device, k_norm_rows);

        let q_f32: HbmTensor<f32, C, m![Streams, Hidden]> =
            elementwise::cast(&mut *device, &self.q_weight);
        let k_w_f32: HbmTensor<f32, C, m![Streams, Hidden]> =
            elementwise::cast(&mut *device, &self.k_weight);
        let qk_w = elementwise::mul(&mut *device, (&q_f32, &k_w_f32));
        let dot = linear::linear(&mut *device, (&h_norm, &k_norm, &qk_w));
        let gate = activation::sigmoid(&mut *device, (&dot, clamp));
        elementwise::addcmul(device, (x, &gate, &value))
    }
}

/// The rows of a table of either float type, one a token ID.
impl<D: Scalar, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, P: M + 'static>
    Module<&HbmTensor<i32, P, m![R]>>
    for Embedding<Vocabulary, Hidden, P, HbmTensor<D, P, m![Vocabulary, Hidden]>>
{
    type Output = HbmTensor<D, P, m![R, Hidden]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, P, m![R]>) -> Self::Output {
        todo!("NPU embedding lookup into contiguous rows")
    }
}
