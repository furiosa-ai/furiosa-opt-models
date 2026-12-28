//! Layers applied in order, rolled or unrolled.
//!
//! - Stateful layers receive one state slot per layer (`&mut [S; N]`); stateless layers take the
//!   hidden value and context alone.
//! - The loop is a kernel difference: an array `[L; N]` places every layer's code before
//!   scheduling, [`Layers`] of it runs one copy of a layer's code every trip.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, unroll};

/// Apply each stateless layer in order, unrolled.
impl<X, L, const N: usize, Ctx: Copy> Module<(X, Ctx)> for [L; N]
where
    L: Module<(X, Ctx), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (mut hidden, ctx): (X, Ctx)) -> X {
        if N > 0 {
            #[unroll]
            for index in 0..N {
                hidden = self.apply(&mut *device, (hidden, ctx), index);
            }
        }
        hidden
    }
}

/// Apply each layer in order with its own state slot, unrolled.
impl<'s, X, LayerState, L, const N: usize, Env: Copy> Module<(X, Env, &'s mut [LayerState; N])>
    for [L; N]
where
    L: Module<(X, Env, &'s mut LayerState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, env, state): (X, Env, &'s mut [LayerState; N]),
    ) -> X {
        if N > 0 {
            #[unroll]
            for (index, slot) in state.iter_mut().enumerate() {
                hidden = self.apply(&mut *device, (hidden, env, slot), index);
            }
        }
        hidden
    }
}

/// The layers of a collection applied in order by the loop `K`, a device loop by default.
#[derive(DeviceSend)]
pub struct Layers<C, K = Rolled> {
    pub layers: C,
    pub kind: K,
}

/// A device loop over the layers: one copy of a layer's code runs every trip.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Rolled;

impl<X, C, Ctx: Copy> Module<(X, Ctx)> for Layers<C, Rolled>
where
    C: Collection<(X, Ctx), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (mut hidden, ctx): (X, Ctx)) -> X {
        if C::COUNT > 0 {
            for index in 0..C::COUNT {
                hidden = self.layers.apply(&mut *device, (hidden, ctx), index);
            }
        }
        hidden
    }
}

impl<'s, X, LayerState, C, const N: usize, Env: Copy> Module<(X, Env, &'s mut [LayerState; N])>
    for Layers<C, Rolled>
where
    C: Collection<(X, Env, &'s mut LayerState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, env, state): (X, Env, &'s mut [LayerState; N]),
    ) -> X {
        const { assert!(C::COUNT == N, "one state slot for each layer") };
        if N > 0 {
            for (index, slot) in state.iter_mut().enumerate() {
                hidden = self.layers.apply(&mut *device, (hidden, env, slot), index);
            }
        }
        hidden
    }
}

/// A fixed number of layers; a trait, as an array and a loop's one body hold layers differently and
/// `Layers` takes either.
pub(crate) trait Collection<Args> {
    /// What a layer returns for `Args`: the next hidden value in a loop.
    type Output;

    /// How many layers the collection holds.
    const COUNT: usize;

    /// Applies the layer at `index` to `args`.
    fn apply(&self, device: &mut Device, args: Args, index: usize) -> Self::Output;
}

/// Each layer has its own parameters.
impl<Args, L: Module<Args>, const N: usize> Collection<Args> for [L; N] {
    type Output = L::Output;

    const COUNT: usize = N;

    fn apply(&self, device: &mut Device, args: Args, index: usize) -> L::Output {
        self[index].forward(device, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    /// A step whose state is its history: it appends its input and returns the history's sum.
    struct Step;

    impl Module<(i32, (), &mut Vec<i32>)> for Step {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, (), history): (i32, (), &mut Vec<i32>)) -> i32 {
            history.push(input);
            history.iter().sum()
        }
    }

    /// An attention that appends its input to the cache view its layer is lent.
    struct Attend;

    impl<'v, 'c> Module<(i32, (), &'v mut &'c mut Vec<i32>)> for Attend {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (x, (), cache): (i32, (), &'v mut &'c mut Vec<i32>),
        ) -> i32 {
            cache.push(x);
            cache.iter().sum()
        }
    }

    struct Double;

    impl Module<i32> for Double {
        type Output = i32;

        fn forward(&self, _: &mut Device, x: i32) -> i32 {
            2 * x
        }
    }

    /// An array of layers, and rolled layers, thread the hidden value through each layer and that
    /// layer's own state.
    #[test]
    fn gives_each_layer_its_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let stack = [Step, Step];
        let mut state = [Vec::new(), Vec::new()];
        assert_eq!(stack.forward(device, (1, (), &mut state)), 1);
        assert_eq!(stack.forward(device, (2, (), &mut state)), 4);
        assert_eq!(state, [vec![1, 2], vec![1, 3]]);
        let rolled = Layers {
            layers: [Step, Step],
            kind: Rolled,
        };
        let mut state = [Vec::new(), Vec::new()];
        assert_eq!(rolled.forward(device, (1, (), &mut state)), 1);
        assert_eq!(rolled.forward(device, (2, (), &mut state)), 4);
        assert_eq!(state, [vec![1, 2], vec![1, 3]]);
    }

    /// A decoder layer of an attention and a stateless MLP composite writes only its own layer's
    /// cache, and a call over another backing leaves the first one's caches as they were.
    #[test]
    fn gives_each_layer_its_cache() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        struct Layer;
        impl<'v, 'c> Module<(i32, (), &'v mut &'c mut Vec<i32>)> for Layer {
            type Output = i32;

            fn forward(
                &self,
                device: &mut Device,
                (x, (), cache): (i32, (), &'v mut &'c mut Vec<i32>),
            ) -> i32 {
                let x = Attend.forward(&mut *device, (x, (), cache));
                let x = Double.forward(&mut *device, x);
                Double.forward(device, x)
            }
        }

        let layers = Layers {
            layers: [Layer, Layer],
            kind: Rolled,
        };
        let mut first = [vec![1], vec![2]];
        let mut state = first.each_mut();
        assert_eq!(layers.forward(device, (1, (), &mut state)), 40);
        let mut second = [Vec::new(), Vec::new()];
        let mut state = second.each_mut();
        assert_eq!(layers.forward(device, (1, (), &mut state)), 16);
        assert_eq!(first, [vec![1, 1], vec![2, 8]]);
        assert_eq!(second, [vec![1], vec![4]]);
    }
}
