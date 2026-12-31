//! Patch embeddings and learned-query pooling shared by vision encoders.
use crate::Module;
use furiosa_opt_std::prelude::*;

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
