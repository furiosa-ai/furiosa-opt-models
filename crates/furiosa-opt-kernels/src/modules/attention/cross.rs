//! Cross-attention: queries projected from the input attend over keys and values from a source.

use super::{Attention, Source, Stored};
use crate::Module;
use furiosa_opt_std::prelude::Device;

/// Attention whose queries come from the input and keys and values from stored source memory: its
/// projection projects only the queries.
pub type Cross<Q, K, W, R, A, P> = Attention<Q, Stored<K, W, R>, A, P>;

/// A source attention reads the source rows and what its attend reads beside them from the env.
impl<'x, 'e, X, E, C, S, Qkv, Projection, Attend, Project, Out> Module<(&'x X, (&'e E, C), S)>
    for Attention<Qkv, Source<Projection>, Attend, Project>
where
    Self: Module<(((&'x X, (&'e E, C)), ()), S), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (input, env, state): (&'x X, (&'e E, C), S)) -> Out {
        self.forward(device, (((input, env), ()), state))
    }
}

/// A stored attention reads this call's access of its layer's memory from the env: a write of the
/// source rows or a read, beside what its attend reads, or a borrowed reader its parent reads.
impl<'x, X, E, S, Qkv, Projection, Write, Read, Attend, Project, Out> Module<(&'x X, E, S)>
    for Attention<Qkv, Stored<Projection, Write, Read>, Attend, Project>
where
    Self: Module<(((&'x X, E), ()), S), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (input, env, state): (&'x X, E, S)) -> Out {
        self.forward(device, (((input, env), ()), state))
    }
}
