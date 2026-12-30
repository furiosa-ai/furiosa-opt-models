//! An array of layers applied in order by a device loop: one copy of a layer's code runs every trip.
//!
//! - Stateful layers receive one state slot each (`&mut [S; N]`); stateless layers take the hidden
//!   value and context alone.
//! - [`Stacked`] layers are held leaf by leaf, each leaf one tensor of every layer, and run in the
//!   same order.

use crate::Module;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use furiosa_opt_std::prelude::Device;

impl<X, L, const N: usize, Ctx: Copy> Module<(X, Ctx)> for [L; N]
where
    L: Module<(X, Ctx), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (mut hidden, ctx): (X, Ctx)) -> X {
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "a device loop runs over an index"
            )]
            for index in 0..N {
                hidden = self[index].forward(&mut *device, (hidden, ctx));
            }
        }
        hidden
    }
}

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
            for (index, slot) in state.iter_mut().enumerate() {
                hidden = self[index].forward(&mut *device, (hidden, env, slot));
            }
        }
        hidden
    }
}

/// `N` layers `L` held as one tree whose every leaf stacks the layers' own; a layer runs as the view
/// of its slice of each.
pub struct Stacked<'m, L: Transfer, const N: usize>(pub &'m L::In<(Depth<N>, Dram)>);

impl<L: Transfer<In<Dram> = L>, const N: usize> Stacked<'_, L, N> {
    fn layer(&self, index: usize) -> L {
        let Ok(layer) = L::map::<(Depth<N>, Dram), Dram, _>(self.0, &mut SliceLayer(index));
        layer
    }
}

impl<X, L, const N: usize, Ctx: Copy> Module<(X, Ctx)> for Stacked<'_, L, N>
where
    L: Transfer<In<Dram> = L> + Module<(X, Ctx), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (mut hidden, ctx): (X, Ctx)) -> X {
        for index in 0..N {
            hidden = self.layer(index).forward(&mut *device, (hidden, ctx));
        }
        hidden
    }
}

impl<'s, X, LayerState, L, const N: usize, Env: Copy> Module<(X, Env, &'s mut [LayerState; N])>
    for Stacked<'_, L, N>
where
    L: Transfer<In<Dram> = L> + for<'l> Module<(X, Env, &'l mut LayerState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, env, state): (X, Env, &'s mut [LayerState; N]),
    ) -> X {
        for (index, slot) in state.iter_mut().enumerate() {
            hidden = (self.layer(index)).forward(&mut *device, (hidden, env, slot));
        }
        hidden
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

    /// An array of layers threads the hidden value through each layer and that layer's own state.
    #[test]
    fn gives_each_layer_its_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let stack = [Step, Step];
        let mut state = [Vec::new(), Vec::new()];
        assert_eq!(stack.forward(device, (1, (), &mut state)), 1);
        assert_eq!(stack.forward(device, (2, (), &mut state)), 4);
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

        let layers = [Layer, Layer];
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
