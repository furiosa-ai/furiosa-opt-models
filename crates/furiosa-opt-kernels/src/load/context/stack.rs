//! Contiguous HBM layer-stack backings for fresh stacking loads and persistent replacement.

use std::collections::{BTreeMap, VecDeque};
use std::future::IntoFuture;

use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostTensor, M, MaterializableScalar, Pair, m,
};
use tokio::task;

use crate::load::LoadError;

/// Stacking state: either fresh layer-by-layer HBM allocations or persistent replacement over
/// existing stacked backings.
pub(super) enum Stack {
    Fresh {
        count: usize,
        layer: usize,
        backings: BTreeMap<String, HbmBuffer>,
    },
    Replace(VecDeque<HbmBuffer>),
}

impl Stack {
    pub(super) fn fresh(count: usize) -> Self {
        Self::Fresh {
            count,
            layer: 0,
            backings: BTreeMap::new(),
        }
    }

    pub(super) fn replace(backings: VecDeque<HbmBuffer>) -> Self {
        Self::Replace(backings)
    }

    pub(super) fn set_layer(&mut self, index: usize) {
        let Self::Fresh { layer, .. } = self else {
            unreachable!("fresh stack set above");
        };
        *layer = index;
    }

    pub(super) fn finish_replace(self) {
        let Self::Replace(remaining) = self else {
            unreachable!("replace stack set above");
        };
        assert!(
            remaining.is_empty(),
            "every old stacked HBM backing was consumed"
        );
    }

    /// Uploads `host` into HBM: a new allocation, or the current layer of a fresh stack backing.
    pub(super) fn upload<D: MaterializableScalar, C: M, S: M, E: M>(
        stack: Option<&mut Self>,
        device: &mut Device,
        path: &str,
        host: &HostTensor<D, E>,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        let failed = |source| LoadError::Device {
            path: path.into(),
            source,
        };
        let Some(Self::Fresh {
            count,
            layer,
            backings,
        }) = stack
        else {
            let transfer = host.to_hbm::<C, S>(&mut device.pdma).into_future();
            return futures_executor::block_on(task::unconstrained(transfer)).map_err(failed);
        };
        // Each chip holds its share of every layer, layer after layer.
        let bytes = HbmTensor::<D, C, S>::size() / C::SIZE;
        let backing = match backings.get(path) {
            Some(backing) => backing,
            None => {
                let backing = HbmBuffer::alloc(device, bytes * *count).map_err(failed)?;
                backings.entry(path.into()).or_insert(backing)
            }
        };
        let at = *layer * bytes;
        let mut slice: HbmTensor<D, C, S> = backing
            .alias(at..at + bytes)
            .and_then(HbmTensor::try_from)
            .map_err(failed)?;
        let write = host
            .to_hbm::<C, S>(&mut device.pdma)
            .output(&mut slice)
            .into_future();
        futures_executor::block_on(task::unconstrained(write)).map_err(failed)?;
        Ok(slice)
    }

    /// Packs `N` layer tensors of one HBM leaf into its single contiguous stacked backing.
    pub(super) fn pack<D: MaterializableScalar, C: M, S: M, const N: usize>(
        &mut self,
        device: Option<&mut Device>,
        path: &str,
        layers: [HbmTensor<D, C, S>; N],
    ) -> Result<HbmBuffer, LoadError> {
        let prior = match self {
            Self::Fresh { backings, .. } => {
                let first = layers.into_iter().next().expect("a stack holds a layer");
                let addr = first.into_buffer().addr();
                let key = backings
                    .iter()
                    .find(|(_, backing)| backing.addr() == addr)
                    .map(|(key, _)| key.clone())
                    .expect("a stacked leaf is the first layer of its backing");
                return Ok(backings.remove(&key).expect("found above"));
            }
            Self::Replace(old) => old
                .pop_front()
                .expect("every stacked HBM leaf has an existing backing"),
        };
        let bytes = HbmTensor::<D, C, S>::size() / C::SIZE;
        let base = prior.addr();
        let buffers: [HbmBuffer; N] = layers.map(HbmTensor::into_buffer);
        if buffers
            .iter()
            .enumerate()
            .all(|(i, buf)| buf.addr() == base + i * bytes)
        {
            return Ok(prior);
        }
        let failed = |source| LoadError::Device {
            path: path.into(),
            source,
        };
        let device = device.expect("an HBM leaf loads through a context with a device");
        let backing = HbmBuffer::alloc(device, bytes * N).map_err(failed)?;
        for (layer, buf) in buffers.into_iter().enumerate() {
            let src: HbmTensor<D, C, S> = HbmTensor::try_from(buf).map_err(failed)?;
            let at = layer * bytes;
            let mut dst: HbmTensor<D, C, S> = backing
                .alias(at..at + bytes)
                .and_then(HbmTensor::try_from)
                .map_err(failed)?;
            let transfer = async {
                let host = src.to_host::<m![{ C }, { S }]>(&mut device.pdma).await?;
                host.to_hbm::<C, S>(&mut device.pdma).output(&mut dst).await
            };
            futures_executor::block_on(task::unconstrained(transfer.into_future()))
                .map_err(failed)?;
        }
        Ok(backing)
    }
}
