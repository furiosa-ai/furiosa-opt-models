//! The weights of one decoder type, behind the erased decoder a root holds.
//!
//! - A decoder keeps its checkpoint, its staged host weights or its HBM weights, and moves between
//!   them; an update builds a new decoder or writes into the held weights.
//! - A call lends the cache's blocks to the root's launch.

use super::cache::Cache;
use super::execution::{Adapting, Root, limits};
use super::{Adapter, Batch, Limits, Output, Packed};
use crate::Error;
use crate::checkpoint::{self, Checkpoint, Load, Quantization, Transfer, View};
use crate::model::HbmWeights;
use crate::registry::ErasedDecoder;
use crate::tensor::{Delta, Lazy, Staged, Tensor, host};
use furiosa_opt_kernels::models::decoder::{Head, KvHeads, Tiling};
use furiosa_opt_kernels::tensor::cache::Blocks as CacheBlocks;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::pin::Pin;

/// A decoder `D` of `checkpoint`'s weights under `scope`, none of them read yet.
pub(crate) fn serve<D>(
    tiling: Tiling,
    checkpoint: Checkpoint,
    scope: &'static str,
    quantization: Option<Quantization>,
) -> Box<dyn ErasedDecoder>
where
    D: Root + Transfer<In<Hbm> = D> + 'static,
    D::In<Lazy>: Load,
    D::In<Delta>: Load,
    D::In<Staged>: Send + Sync + 'static,
{
    Box::new(TypedDecoder::<D> {
        state: DecoderState::Storage(checkpoint),
        tiling,
        scope,
        quantization,
    })
}

enum DecoderState<D: Transfer> {
    Storage(Checkpoint),
    Host(D::In<Staged>),
    Hbm(HbmWeights<D>),
}

struct TypedDecoder<D: Transfer> {
    state: DecoderState<D>,
    tiling: Tiling,
    scope: &'static str,
    quantization: Option<Quantization>,
}

impl<D: Transfer> TypedDecoder<D> {
    fn with(&self, state: DecoderState<D>) -> Self {
        Self {
            state,
            tiling: self.tiling,
            scope: self.scope,
            quantization: self.quantization,
        }
    }
}

impl<D> ErasedDecoder for TypedDecoder<D>
where
    D: Root + Transfer<In<Hbm> = D> + 'static,
    D::In<Lazy>: Load,
    D::In<Delta>: Load,
    D::In<Staged>: Send + Sync + 'static,
{
    fn limits(&self) -> Limits {
        limits::<D::Size>(D::ADAPTERS, self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        <D::Adapting as Adapting<D::Size>>::adapter(checkpoint)
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match (&self.state, device) {
            (DecoderState::Storage(checkpoint), None) => {
                checkpoint::read_quantized(checkpoint.view(), self.quantization, |source| {
                    let storage = checkpoint::load_at::<D::In<Lazy>>(source, self.scope)?;
                    checkpoint::to_host::<D>(&storage)
                })?
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                checkpoint::download::<D>(weights.check()?, device)?
            }
            _ => unreachable!("to_host expects Storage without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(DecoderState::Host(decoder))))
    }

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match &self.state {
            DecoderState::Storage(checkpoint) => {
                checkpoint::read_quantized(checkpoint.view(), self.quantization, |source| {
                    let storage = checkpoint::load_at::<D::In<Lazy>>(source, self.scope)?;
                    checkpoint::to_hbm::<D>(&storage, device)
                })?
            }
            DecoderState::Host(decoder) => checkpoint::upload::<D>(decoder, device)?,
            DecoderState::Hbm(_) => unreachable!("HBM decoder is already in HBM"),
        };
        Ok(Box::new(
            self.with(DecoderState::Hbm(HbmWeights::new(decoder))),
        ))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn ErasedDecoder>, Error> {
        let state = match (&self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(updates, self.quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, self.scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                DecoderState::Host(next)
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                let next = weights.replace(|decoder| {
                    checkpoint::read_quantized(updates, self.quantization, |source| {
                        let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, self.scope)?;
                        checkpoint::replace::<D>(decoder, &patch, device)
                    })
                })?;
                DecoderState::Hbm(next)
            }
            _ => unreachable!("replace expects Host without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(state)))
    }

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error> {
        let scope = self.scope;
        let quantization = self.quantization;
        match (&mut self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(updates, quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                *decoder = next;
                Ok(())
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                weights.check_exclusive()?;
                let patch = checkpoint::read_quantized(updates, quantization, |source| {
                    checkpoint::load_delta_at::<D::In<Delta>>(source, scope)
                })?;
                weights.overwrite(|decoder| checkpoint::overwrite::<D>(decoder, &patch, device))
            }
            _ => unreachable!("overwrite expects Host without a device or Hbm with a device"),
        }
    }

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        caches: &'a [&'a Cache],
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = Result<Tensor, Error>> + Send + 'a>> {
        let DecoderState::Hbm(weights) = &self.state else {
            unreachable!("HBM memory holds loaded weights");
        };
        let tiling = self.tiling;
        Box::pin(async move {
            let decoder = weights.check()?;
            let limits = limits::<D::Size>(D::ADAPTERS, tiling);
            let packed = Packed::new(batch, &limits, caches)?;
            let &[cache] = caches else {
                unreachable!("a packed call holds the one cache its limits list");
            };
            let mut blocks = cache.lend(|layers| {
                let layers: Vec<_> = (layers.iter())
                    .map(|layer| layer.clone().into_buffer())
                    .collect();
                CacheBlocks::<KvHeads, Head>::from_buffers(layers).map_err(Error::from)
            })?;
            let rows = decoder.call(device, &mut blocks, packed, tiling).await?;
            rows.into_tensor::<Chip>()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Dtype, Rows};
    use furiosa_opt_kernels::models::decoder::qwen3;
    use furiosa_opt_std::prelude::Topology;
    use std::convert::Infallible;

    axes![Width = 8];
    type Weight = HbmTensor<f32, Chip, m![Width]>;

    /// A decoder of one weight, which no test calls.
    impl Root for Weight {
        type Size = qwen3::Size<"8B">;
        type Scalar = i32;
        type Row = m![1];
        type Selected = m![1];
        type Adapting = Infallible;
        const OUTPUT: Output = Output::Tokens;
        const CHIPS: usize = 1;

        async fn call(
            &self,
            _: &mut Device,
            _: &mut CacheBlocks<KvHeads, Head>,
            _: Packed<'_, Infallible>,
            _: Tiling,
        ) -> Result<Rows<i32, m![1]>, Error> {
            unreachable!("no call is launched")
        }
    }

    /// A delta refused before any transfer leaves the HBM weights readable and writable, from
    /// tensors of either host memory.
    #[test]
    fn a_refused_delta_does_not_poison_hbm_weights() -> Result<(), Error> {
        let checkpoint = |tensors: &[(&str, usize)]| {
            let tensors = tensors.iter().map(|&(name, len)| {
                let bytes = vec![0; len * size_of::<f32>()];
                let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![len], Dtype::F32)?;
                Ok((name.to_owned(), stored))
            });
            Ok::<_, Error>(Checkpoint {
                tensors: tensors.collect::<Result<_, Error>>()?,
                ..Default::default()
            })
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = checkpoint(&[("weight", Width::SIZE)])?;
        let mut decoder = serve::<Weight>(Tiling::Adaptive, valid.clone(), "weight", None)
            .to_device(&mut device)?;

        let misshapen = checkpoint(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), misshapen.view()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        decoder.to_host(Some(&mut device))?;

        let unread = checkpoint(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), unread.view()),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        decoder.to_host(Some(&mut device))?;

        decoder.overwrite(Some(&mut device), valid.view())?;
        let staged = valid.tensors.iter();
        let staged = staged
            .map(|(name, stored)| Ok((name.clone(), stored.to_host()?)))
            .collect::<Result<std::collections::BTreeMap<_, _>, Error>>()?;
        decoder.overwrite(Some(&mut device), View::from_tensors(&staged))
    }
}
