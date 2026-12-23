//! Latent attention: queries attend over a cache of shared key/value latents, all rows or the
//! rows a selector picks.

use super::{Attention, KeyValue, Selected};
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Latent attention over the history rows a selector picks for each query.
pub type Sparse<Q, W, S, A, P> = Attention<Q, Selected<W, S>, A, P>;

/// Projects the queries and the shared key/value latent, rotating only their rotary channels.
#[derive(DeviceSend)]
pub struct LatentProjection<Query, KeyValue, Norm, Phases, Rotate, Absorb> {
    pub query: Query,
    pub key_value: KeyValue,
    pub norm: Norm,
    pub phases: Phases,
    pub rotate: Rotate,
    pub absorb: Absorb,
}

impl<
    X,
    P,
    Q,
    RotaryQuery,
    L,
    RotaryKey,
    NormalizedLatent,
    F,
    RotatedQuery,
    RotatedKey,
    AbsorbedQuery,
    Query,
    KeyValue,
    Norm,
    Phases,
    Rotate,
    Absorb,
> Module<(&X, &P)> for LatentProjection<Query, KeyValue, Norm, Phases, Rotate, Absorb>
where
    Query: for<'x> Module<&'x X, Output = (Q, RotaryQuery)>,
    KeyValue: for<'x> Module<&'x X, Output = (L, RotaryKey)>,
    Norm: for<'x> Module<&'x L, Output = NormalizedLatent>,
    Phases: for<'x> Module<&'x P, Output = F>,
    Rotate: for<'a> Module<(&'a RotaryQuery, &'a RotaryKey, &'a F), Output = (RotatedQuery, RotatedKey)>,
    Absorb: for<'x> Module<&'x Q, Output = AbsorbedQuery>,
{
    type Output = ((AbsorbedQuery, RotatedQuery), NormalizedLatent, RotatedKey);

    fn forward(&self, device: &mut Device, (input, positions): (&X, &P)) -> Self::Output {
        let (query, query_rotary) = self.query.forward(&mut *device, input);
        let (latent, key_rotary) = self.key_value.forward(&mut *device, input);
        let latent = self.norm.forward(&mut *device, &latent);
        let phases = self.phases.forward(&mut *device, positions);
        let (query_rotary, key_rotary) = self
            .rotate
            .forward(&mut *device, (&query_rotary, &key_rotary, &phases));
        let query = self.absorb.forward(device, &query);
        ((query, query_rotary), latent, key_rotary)
    }
}

/// Attention over a cache of key/value latents, one per token.
pub type Latent<Q, W, A, P> = Attention<Q, KeyValue<W, ()>, A, P>;
