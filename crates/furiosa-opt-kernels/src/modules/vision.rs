//! Patch embeddings and learned-query pooling shared by vision encoders.
use crate::Module;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::At;
pub use crate::functional::embedding::scatter::{RegisterShape, Run};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Projects patches, prepends a prefix, adds position values and normalizes the sequence.
#[derive(DeviceSend)]
pub struct Embedding<Project, Prefix, Position, Norm, Add> {
    /// Projection from input patches to hidden features.
    pub project: Project,
    /// Adds the learned prefix to the patch sequence.
    pub prefix: Prefix,
    /// Position values with the same type as the prefixed hidden sequence.
    pub position: Position,
    /// Normalization after adding position values.
    pub norm: Norm,
    /// Combines hidden and position values.
    pub add: Add,
}

impl<I, X, Y, Project, Prefix, Position, Norm, Add> Module<I>
    for Embedding<Project, Prefix, Position, Norm, Add>
where
    Project: Module<I, Output = X>,
    Prefix: Module<X, Output = Position>,
    Add: for<'a, 'b> Module<(&'a Position, &'b Position), Output = Position>,
    Norm: Module<Position, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: I) -> Y {
        let patches = self.project.forward(&mut *device, input);
        let hidden = self.prefix.forward(&mut *device, patches);
        let hidden = self.add.forward(&mut *device, (&hidden, &self.position));
        self.norm.forward(device, hidden)
    }
}

/// Prepends a stored prefix to an input sequence along the concatenation axis.
#[derive(DeviceSend)]
pub struct Prepend<Prefix, Concat> {
    /// Learned values placed before the input sequence.
    pub prefix: Prefix,
    /// Concatenation with prefix as the first operand.
    pub concat: Concat,
}

impl<X, Prefix, Z, Concat> Module<X> for Prepend<Prefix, Concat>
where
    Concat: for<'a, 'b> Module<(&'a Prefix, &'b X), Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: X) -> Z {
        self.concat.forward(device, (&self.prefix, &input))
    }
}

/// Pools hidden features with learned queries, then applies a residual transformation.
#[derive(DeviceSend)]
pub struct AttentionPool<Probe, Query, Key, Value, Attend, Project, Residual> {
    /// Learned input to the query projection.
    pub probe: Probe,
    /// Projects the learned probe into attention queries.
    pub query: Query,
    /// Projects hidden features into attention keys.
    pub key: Key,
    /// Projects hidden features into attention values.
    pub value: Value,
    /// Attention from learned queries to the hidden features.
    pub attend: Attend,
    /// Output projection of the attended values.
    pub project: Project,
    /// Residual transformation of the pooled output.
    pub residual: Residual,
}

impl<X, Probe, Q, K, V, A, Y, O, Query, Key, Value, Attend, Project, Residual> Module<&X>
    for AttentionPool<Probe, Query, Key, Value, Attend, Project, Residual>
where
    Query: for<'x> Module<&'x Probe, Output = Q>,
    Key: for<'x> Module<&'x X, Output = K>,
    Value: for<'x> Module<&'x X, Output = V>,
    Attend: for<'a, 'b, 'c> Module<(&'a Q, &'b K, &'c V), Output = A>,
    Project: for<'x> Module<&'x A, Output = Y>,
    Residual: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, hidden: &X) -> O {
        let query = self.query.forward(&mut *device, &self.probe);
        let key = self.key.forward(&mut *device, hidden);
        let value = self.value.forward(&mut *device, hidden);
        let attended = self.attend.forward(&mut *device, (&query, &key, &value));
        let pooled = self.project.forward(&mut *device, &attended);
        self.residual.forward(device, &pooled)
    }
}

/// Project nonoverlapping image patches into feature rows in row-major grid order.
#[derive(DeviceSend)]
pub struct Patch<
    Channels: AxisName,
    Width: AxisName,
    Height: AxisName,
    Columns: AxisName,
    D: Scalar = f32,
    Bias = HbmTensor<D, m![1], m![Width]>,
> {
    /// Projection coefficients ordered by output feature, channel, patch row and column.
    pub weight: HbmTensor<D, m![1], m![Width, Channels, Height, Columns]>,
    /// The additive bias per output feature, or `()` for none.
    pub bias: Bias,
}

/// `N` learned rows written over rows `AT..AT + N` of a stream, after its `AT` tokens: the rows of
/// its checkpoint tensor, then zero rows, held as `T`, the HBM tensor or a borrow of it.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Registers<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M = m![1],
    T = HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>,
    const SHAPE: RegisterShape = { RegisterShape::Flattened },
> {
    pub rows: T,
    pub shape: PhantomData<fn() -> (W, Chips)>,
}

impl<
    W: AxisName,
    R: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M,
    T,
    const SHAPE: RegisterShape,
> Module<HbmTensor<f32, Chips, m![R, W]>> for Registers<W, AT, N, Chips, T, SHAPE>
where
    T: Borrow<HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>>,
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        stream: HbmTensor<f32, Chips, m![R, W]>,
    ) -> Self::Output {
        scatter(device, (stream, self.rows.borrow(), At::<AT>))
    }
}
