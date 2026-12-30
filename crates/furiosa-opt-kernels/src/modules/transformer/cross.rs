//! A layer that attends over its own rows, then over a source's.

use crate::Module;
use crate::modules::residual::Residual;
use furiosa_opt_std::prelude::{Device, DeviceSend};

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
    X,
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
        X,
        (AttentionEnv, CrossEnv),
        &'s mut (AttentionState, CrossState),
    )> for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x> Module<(&'x X, AttentionEnv, &'s mut AttentionState), Output = X>,
    Cross: for<'x> Module<(&'x X, CrossEnv, &'s mut CrossState), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Norm: for<'x> Module<&'x X, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (first, second)): (
            X,
            (AttentionEnv, CrossEnv),
            &'s mut (AttentionState, CrossState),
        ),
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, first));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, second));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}

/// Self-attention and cross-attention write and read one shared storage, in that order.
impl<'s, X, AttentionEnv, CrossEnv, S, Attention, Cross, FeedForward, Norm, Add>
    Module<(X, (AttentionEnv, CrossEnv), (&'s mut S,))>
    for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x, 't> Module<(&'x X, AttentionEnv, &'t mut S), Output = X>,
    Cross: for<'x, 't> Module<(&'x X, CrossEnv, &'t mut S), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Norm: for<'x> Module<&'x X, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (storage,)): (X, (AttentionEnv, CrossEnv), (&'s mut S,)),
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, &mut *storage));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, &mut *storage));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}
