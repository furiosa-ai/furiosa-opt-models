//! A layer that attends over its own rows, then over a source's.

use crate::Module;
use crate::modules::residual::Residual;
use crate::tensor::prelude::{Device, DeviceSend};

/// Applies pre-norm residual steps for self-attention, encoder cross-attention and feed-forward.
#[derive(DeviceSend)]
pub struct CrossLayer<Attention, Cross, FeedForward, Norm, Add> {
    pub attention: Attention,
    pub cross: Cross,
    pub feedforward: FeedForward,
    /// Input norms for self-attention, cross-attention and feed-forward, in that order.
    pub norms: [Norm; 3],
    pub add: Add,
}

/// The env holds the self-attention's env, then the cross-attention's; each attention branch has
/// its own state slot.
impl<
    's,
    I,
    AttentionEnv,
    CrossEnv,
    AttentionState,
    CrossState,
    Attention,
    Cross,
    FeedForward,
    Norm,
    Add,
>
    Module<(
        I,
        (AttentionEnv, CrossEnv),
        &'s mut (AttentionState, CrossState),
    )> for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x> Module<(&'x I, AttentionEnv, &'s mut AttentionState), Output = I>,
    Cross: for<'x> Module<(&'x I, CrossEnv, &'s mut CrossState), Output = I>,
    FeedForward: for<'x> Module<&'x I, Output = I>,
    Norm: for<'x> Module<&'x I, Output = I>,
    Add: for<'a, 'b> Module<(&'a I, &'b I), Output = I>,
{
    type Output = I;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (first, second)): (
            I,
            (AttentionEnv, CrossEnv),
            &'s mut (AttentionState, CrossState),
        ),
    ) -> I {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, first));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, second));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}

/// Self-attention and cross-attention write and read one shared storage, in that order.
impl<'s, I, AttentionEnv, CrossEnv, S, Attention, Cross, FeedForward, Norm, Add>
    Module<(I, (AttentionEnv, CrossEnv), (&'s mut S,))>
    for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x, 't> Module<(&'x I, AttentionEnv, &'t mut S), Output = I>,
    Cross: for<'x, 't> Module<(&'x I, CrossEnv, &'t mut S), Output = I>,
    FeedForward: for<'x> Module<&'x I, Output = I>,
    Norm: for<'x> Module<&'x I, Output = I>,
    Add: for<'a, 'b> Module<(&'a I, &'b I), Output = I>,
{
    type Output = I;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (storage,)): (I, (AttentionEnv, CrossEnv), (&'s mut S,)),
    ) -> I {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, &mut *storage));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, &mut *storage));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}
