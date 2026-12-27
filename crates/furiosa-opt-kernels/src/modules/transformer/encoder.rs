//! An encoder stack that copies selected layer inputs out as features before its final norm.

use crate::Module;
use crate::ops::functional::index::scatter::Store;
use furiosa_opt_std::prelude::{
    Broadcast, Device, DeviceSend, HbmTensor, M, MaterializableScalar, m, unroll,
};

/// Applies the layers and the final norm, copying selected layer inputs out as features.
#[derive(DeviceSend)]
pub struct Encoder<Embedding, Layers, Norm> {
    pub embedding: Embedding,
    pub layers: Layers,
    pub norm: Norm,
}

/// The state holds one slot per layer; each slot is lent by index.
impl<
    's,
    I,
    Embedding,
    Layer,
    Norm,
    LayerState,
    D: MaterializableScalar,
    S: M,
    const COUNT: usize,
    Env: Copy,
>
    Module<(
        (
            I,
            &mut [HbmTensor<D, m![1], S>; COUNT],
            &mut HbmTensor<D, m![1], S>,
        ),
        Env,
        &'s mut [LayerState; COUNT],
    )> for Encoder<Embedding, [Layer; COUNT], Norm>
where
    Embedding: Module<I, Output = HbmTensor<D, m![1], S>>,
    Layer: for<'t> Module<
            (HbmTensor<D, m![1], S>, Env, &'t mut LayerState),
            Output = HbmTensor<D, m![1], S>,
        >,
    Norm: Module<HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
{
    type Output = HbmTensor<D, m![1], S>;

    fn forward(
        &self,
        device: &mut Device,
        ((input, features, last), env, layers): (
            (I, &mut [Self::Output; COUNT], &mut Self::Output),
            Env,
            &'s mut [LayerState; COUNT],
        ),
    ) -> Self::Output {
        let mut hidden = self.embedding.forward(&mut *device, input);
        if COUNT > 0 {
            #[unroll]
            for index in 0..COUNT {
                Store.forward(&mut *device, (&hidden, &mut features[index]));
                hidden =
                    self.layers[index].forward(&mut *device, (hidden, env, &mut layers[index]));
            }
        }
        Store.forward(&mut *device, (&hidden, last));
        self.norm.forward(device, hidden)
    }
}

/// Capture selected layer inputs without allocating every intermediate activation.
impl<
    's,
    I,
    Embedding,
    Layer,
    Norm,
    LayerState,
    D: MaterializableScalar,
    S: M,
    const DEPTH: usize,
    const COUNT: usize,
    Env: Copy,
>
    Module<(
        (I, (&[usize; COUNT], &mut [HbmTensor<D, m![1], S>; COUNT])),
        Env,
        &'s mut [LayerState; DEPTH],
    )> for Encoder<Embedding, [Layer; DEPTH], Norm>
where
    Embedding: Module<I, Output = HbmTensor<D, m![1], S>>,
    Layer: for<'t> Module<
            (HbmTensor<D, m![1], S>, Env, &'t mut LayerState),
            Output = HbmTensor<D, m![1], S>,
        >,
    Norm: Module<HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
{
    type Output = HbmTensor<D, m![1], S>;

    fn forward(
        &self,
        device: &mut Device,
        ((input, (indices, features)), env, layers): (
            (I, (&[usize; COUNT], &mut [Self::Output; COUNT])),
            Env,
            &'s mut [LayerState; DEPTH],
        ),
    ) -> Self::Output {
        let mut hidden = self.embedding.forward(&mut *device, input);
        if DEPTH > 0 {
            #[unroll]
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires index ranges"
            )]
            for index in 0..DEPTH {
                if COUNT > 0 {
                    #[unroll]
                    for capture in 0..COUNT {
                        if indices[capture] == index {
                            Store.forward(&mut *device, (&hidden, &mut features[capture]));
                        }
                    }
                }
                hidden =
                    self.layers[index].forward(&mut *device, (hidden, env, &mut layers[index]));
            }
        }
        if COUNT > 0 {
            #[unroll]
            for capture in 0..COUNT {
                if indices[capture] == DEPTH {
                    Store.forward(&mut *device, (&hidden, &mut features[capture]));
                }
            }
        }
        self.norm.forward(device, hidden)
    }
}
