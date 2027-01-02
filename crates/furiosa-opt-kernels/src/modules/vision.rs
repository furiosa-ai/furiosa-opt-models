//! Patch embeddings shared by vision encoders.

use crate::Module;
use crate::modules::convolution::Convolution;
use crate::tensor::prelude::*;

/// Nonoverlapping image patch projection into feature rows in row-major grid order.
pub type Patch<Channels, Width, Height, Columns, D = f32, Bias = HbmTensor<D, m![1], m![Width]>> =
    Convolution<HbmTensor<D, m![1], m![Width, Channels, Height, Columns]>, Bias>;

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

impl<I, H, Y, Project, Prefix, Position, Norm, Add> Module<I>
    for Embedding<Project, Prefix, Position, Norm, Add>
where
    Project: Module<I, Output = H>,
    Prefix: Module<H, Output = Position>,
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
