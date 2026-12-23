//! HBM, host, and storage leaves: built from a checkpoint or from a host value (or a function
//! making it), transferred between storage, host, and HBM, written in place, or borrowed.

use std::future::IntoFuture;
use std::sync::Arc;

use furiosa_opt_std::prelude::{
    HbmTensor, HostBuffer, HostTensor, M, MaterializableScalar, Pair, m, same_layout,
};
use tokio::task;

use super::{Checkpoint, Context, Load, LoadError};
use crate::tensor::memory::Source;

/// The leaf at the current name, in HBM; a leaf of a tie target is split into two owners of its
/// storage, one for each tied field of its type. Chips that each hold every value read one copy.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Checkpoint>
    for HbmTensor<D, C, S>
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let upload = |cx: &mut Context<'_>| match Checkpoint::splits::<C, S>() {
            true => {
                let host = from.host::<D, S, m![{ C }, { S }]>(cx)?;
                cx.upload::<D, C, S, _>(&host)
            }
            false => {
                let host = from.host::<D, S, S>(cx)?;
                cx.upload::<D, C, S, _>(&host)
            }
        };
        context.checkpoint(from, |cx| cx.leaf(from, upload, Context::owners))
    }
}

/// The leaf at the current name written in place: one rule of an update.
impl<'t, 's, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(&'t mut HbmTensor<D, C, S>, &'s Checkpoint)> for &'t mut HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut HbmTensor<D, C, S>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.optional(|cx| {
                cx.overwrite::<HbmTensor<D, C, S>>(from, |cx| {
                    let written = match Checkpoint::splits::<C, S>() {
                        true => {
                            let host = from.host::<D, S, m![{ C }, { S }]>(cx)?;
                            let write = host.to_hbm::<C, S>(&mut cx.device().pdma);
                            let write = write.output(&mut *into).into_future();
                            futures_executor::block_on(task::unconstrained(write))
                        }
                        false => {
                            let host = from.host::<D, S, S>(cx)?;
                            let write = host.to_hbm::<C, S>(&mut cx.device().pdma);
                            let write = write.output(&mut *into).into_future();
                            futures_executor::block_on(task::unconstrained(write))
                        }
                    };
                    written.map_err(|source| LoadError::Device {
                        path: cx.path(),
                        source,
                    })
                })
            })
        })?;
        Ok(into)
    }
}

/// `from`, a leaf built in this traversal, copied into `into`'s storage. The device copies only
/// between HBM and host, so the copy goes through host memory.
impl<'t, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(&'t mut HbmTensor<D, C, S>, HbmTensor<D, C, S>)> for &'t mut HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut HbmTensor<D, C, S>, HbmTensor<D, C, S>),
    ) -> Result<Self, LoadError> {
        let path = context.path();
        let device = context.device();
        let copy = async {
            let host = from.to_host::<m![{ C }, { S }]>(&mut device.pdma).await?;
            host.to_hbm::<C, S>(&mut device.pdma)
                .output(&mut *into)
                .await
        };
        futures_executor::block_on(task::unconstrained(copy.into_future()))
            .map_err(|source| LoadError::Device { path, source })?;
        Ok(into)
    }
}

/// A `T<Hbm>` leaf borrowed as a `T<&Hbm>` leaf.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a HbmTensor<D, C, S>>
    for &'a HbmTensor<D, C, S>
{
    fn load(_: &mut Context<'_>, from: &'a HbmTensor<D, C, S>) -> Result<Self, LoadError> {
        Ok(from)
    }
}

/// A `T<Hbm>` leaf cloned structurally in O(1) by aliasing its HBM storage.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a HbmTensor<D, C, S>>
    for HbmTensor<D, C, S>
{
    fn load(_: &mut Context<'_>, from: &'a HbmTensor<D, C, S>) -> Result<Self, LoadError> {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        Ok(unsafe { from.view().alias::<C, S>() })
    }
}

/// The HBM leaf at the current name replaced from a checkpoint, or aliased zero-copy if absent.
impl<'a, 's, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(&'a HbmTensor<D, C, S>, &'s Checkpoint)> for HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a HbmTensor<D, C, S>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            match cx.optional(|cx| <Self as Load<&'s Checkpoint>>::load(cx, from))? {
                Some(value) => Ok(value),
                None => {
                    // SAFETY: parameters are read-only; the alias names the same cells in the same order.
                    Ok(unsafe { old.view().alias::<C, S>() })
                }
            }
        })
    }
}

/// A leaf whose value is built on host, as a computed or joined leaf's is, laid out as `E` (one
/// copy, the whole tensor, or every chip's share) and copied into a new allocation in HBM of the
/// context's device; it takes part in a tie as a checkpoint leaf does.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M> Load<HostTensor<D, E>>
    for HbmTensor<D, C, S>
{
    fn load(context: &mut Context<'_>, host: HostTensor<D, E>) -> Result<Self, LoadError> {
        context.share(|cx| cx.upload::<D, C, S, E>(&host), Context::owners)
    }
}

/// A leaf whose value is built on host, laid out as `E`, written into `into`'s storage.
impl<'t, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<(&'t mut HbmTensor<D, C, S>, HostTensor<D, E>)> for &'t mut HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (&'t mut HbmTensor<D, C, S>, HostTensor<D, E>),
    ) -> Result<Self, LoadError> {
        let path = context.path();
        let device = context.device();
        let write = host.to_hbm::<C, S>(&mut device.pdma).output(&mut *into);
        futures_executor::block_on(task::unconstrained(write.into_future()))
            .map_err(|source| LoadError::Device { path, source })?;
        Ok(into)
    }
}

/// A leaf from a function of its host value: a converted leaf checks its parts' headers first,
/// and only a leaf that holds bytes calls the function.
impl<'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<&'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>> for HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        build: &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        Self::load(context, build()?)
    }
}

/// A leaf whose host value `build` makes, written into `into`'s storage.
impl<'t, 'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<(
        &'t mut HbmTensor<D, C, S>,
        &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
    )> for &'t mut HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (into, build): (
            &'t mut HbmTensor<D, C, S>,
            &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
        ),
    ) -> Result<Self, LoadError> {
        <&mut HbmTensor<D, C, S> as Load<_>>::load(context, (into, build()?))
    }
}

/// A `T<Host>` leaf uploaded into a new HBM allocation of the context's device.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<&'a Arc<HostTensor<D, m![{ C }, { S }]>>> for HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        host: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
    ) -> Result<Self, LoadError> {
        context.share(
            |cx| cx.upload::<D, C, S, m![{ C }, { S }]>(host.as_ref()),
            Context::owners,
        )
    }
}

/// A `T<Storage>` leaf streamed into a new HBM allocation of the context's device.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Source<D, C, S>>
    for HbmTensor<D, C, S>
{
    fn load(context: &mut Context<'_>, from: &'a Source<D, C, S>) -> Result<Self, LoadError> {
        context.share(
            |cx| {
                let host = from.read()?;
                cx.upload::<D, C, S, m![{ C }, { S }]>(&host)
            },
            Context::owners,
        )
    }
}

/// A `T<Host>` leaf written into `into`'s existing HBM storage.
impl<'t, 'a, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(
        &'t mut HbmTensor<D, C, S>,
        &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
    )> for &'t mut HbmTensor<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (
            &'t mut HbmTensor<D, C, S>,
            &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
        ),
    ) -> Result<Self, LoadError> {
        let path = context.path();
        let device = context.device();
        let write = host.to_hbm::<C, S>(&mut device.pdma).output(&mut *into);
        futures_executor::block_on(task::unconstrained(write.into_future()))
            .map_err(|source| LoadError::Device { path, source })?;
        Ok(into)
    }
}

/// The leaf at the current name, staged in host memory as `m![{ C }, { S }]`; a tie target shares
/// its [`Arc`] with tied fields of its type.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Checkpoint>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let stage = |cx: &mut Context<'_>| from.host::<D, S, m![{ C }, { S }]>(cx).map(Arc::new);
        let share = |_: &Context<'_>, leaf: Self| Ok((Arc::clone(&leaf), leaf));
        context.checkpoint(from, |cx| cx.leaf(from, stage, share))
    }
}

/// The host leaf at the current name replaced from a checkpoint, or cloned in O(1) if absent.
impl<'a, 's, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(&'a Arc<HostTensor<D, m![{ C }, { S }]>>, &'s Checkpoint)>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a Arc<HostTensor<D, m![{ C }, { S }]>>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            match cx.optional(|cx| <Self as Load<&'s Checkpoint>>::load(cx, from))? {
                Some(value) => Ok(value),
                None => Ok(Arc::clone(old)),
            }
        })
    }
}

/// The host leaf at the current name updated from a checkpoint, rebinding tied fields to the new
/// [`Arc`].
impl<'t, 's, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(&'t mut Arc<HostTensor<D, m![{ C }, { S }]>>, &'s Checkpoint)>
    for &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Arc<HostTensor<D, m![{ C }, { S }]>>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            if let Some(leaf) = cx.optional(|cx| {
                let stage =
                    |cx: &mut Context<'_>| from.host::<D, S, m![{ C }, { S }]>(cx).map(Arc::new);
                let share = |_: &Context<'_>, leaf: Arc<HostTensor<D, m![{ C }, { S }]>>| {
                    Ok((Arc::clone(&leaf), leaf))
                };
                cx.leaf(from, stage, share)
            })? {
                *into = leaf;
            }
            Ok(())
        })?;
        Ok(into)
    }
}

/// `from`, a host leaf built in this traversal, written into `into`.
impl<'t, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<(
        &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
        Arc<HostTensor<D, m![{ C }, { S }]>>,
    )> for &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        _: &mut Context<'_>,
        (into, from): (
            &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
            Arc<HostTensor<D, m![{ C }, { S }]>>,
        ),
    ) -> Result<Self, LoadError> {
        *into = from;
        Ok(into)
    }
}

/// A `T<Host>` leaf borrowed as a `T<&Host>` leaf.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<&'a Arc<HostTensor<D, m![{ C }, { S }]>>> for &'a Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        _: &mut Context<'_>,
        from: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
    ) -> Result<Self, LoadError> {
        Ok(from)
    }
}

/// A `T<Host>` leaf cloned structurally in O(1) via [`Arc::clone`].
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static>
    Load<&'a Arc<HostTensor<D, m![{ C }, { S }]>>> for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        _: &mut Context<'_>,
        from: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
    ) -> Result<Self, LoadError> {
        Ok(Arc::clone(from))
    }
}

/// A `T<Hbm>` leaf downloaded into a shared host tensor laid out as `m![{ C }, { S }]`.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a HbmTensor<D, C, S>>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(context: &mut Context<'_>, hbm: &'a HbmTensor<D, C, S>) -> Result<Self, LoadError> {
        let path = context.path();
        let device = context.device();
        let read = hbm.to_host::<m![{ C }, { S }]>(&mut device.pdma);
        futures_executor::block_on(task::unconstrained(read.into_future()))
            .map(Arc::new)
            .map_err(|source| LoadError::Device { path, source })
    }
}

/// A leaf built on host, laid out as `E`, stored as `m![{ C }, { S }]` inside a shared [`Arc`].
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M> Load<HostTensor<D, E>>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(context: &mut Context<'_>, host: HostTensor<D, E>) -> Result<Self, LoadError> {
        let share = |_: &Context<'_>, leaf: Self| Ok((Arc::clone(&leaf), leaf));
        context.share(|_| Ok(Arc::new(lay_out::<D, C, S, E>(host))), share)
    }
}

/// A leaf built on host, laid out as `E`, written into `into` as `m![{ C }, { S }]`.
impl<'t, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<(
        &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
        HostTensor<D, E>,
    )> for &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        _: &mut Context<'_>,
        (into, host): (
            &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
            HostTensor<D, E>,
        ),
    ) -> Result<Self, LoadError> {
        *into = Arc::new(lay_out::<D, C, S, E>(host));
        Ok(into)
    }
}

/// A host leaf built from a function of its host value.
impl<'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<&'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        context: &mut Context<'_>,
        build: &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        Self::load(context, build()?)
    }
}

/// A host leaf built from a function of its host value, written into `into`.
impl<'t, 'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<(
        &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
        &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
    )> for &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(
        context: &mut Context<'_>,
        (into, build): (
            &'t mut Arc<HostTensor<D, m![{ C }, { S }]>>,
            &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
        ),
    ) -> Result<Self, LoadError> {
        <&mut Arc<HostTensor<D, m![{ C }, { S }]>> as Load<_>>::load(context, (into, build()?))
    }
}

/// A `T<Storage>` leaf materialized into a shared host tensor laid out as `m![{ C }, { S }]`.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Source<D, C, S>>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    fn load(context: &mut Context<'_>, from: &'a Source<D, C, S>) -> Result<Self, LoadError> {
        let share = |_: &Context<'_>, leaf: Self| Ok((Arc::clone(&leaf), leaf));
        context.share(|_| from.read().map(Arc::new), share)
    }
}

/// The leaf at the current name, validated without reading weight bytes; a tie target shares its
/// [`Source`] with tied fields of its type.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Checkpoint>
    for Source<D, C, S>
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let bind = |cx: &mut Context<'_>| from.source::<D, C, S>(cx);
        let share = |_: &Context<'_>, leaf: Self| Ok((leaf.clone(), leaf));
        context.checkpoint(from, |cx| cx.leaf(from, bind, share))
    }
}

/// A `T<Storage>` leaf borrowed as a `T<&Storage>` leaf.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Source<D, C, S>>
    for &'a Source<D, C, S>
{
    fn load(_: &mut Context<'_>, from: &'a Source<D, C, S>) -> Result<Self, LoadError> {
        Ok(from)
    }
}

/// A `T<Storage>` leaf cloned structurally in O(1) via [`Source::clone`].
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Source<D, C, S>>
    for Source<D, C, S>
{
    fn load(_: &mut Context<'_>, from: &'a Source<D, C, S>) -> Result<Self, LoadError> {
        Ok(from.clone())
    }
}

/// A leaf built on host, laid out as `E`, stored as a [`Source`] laid out as `m![{ C }, { S }]`.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M> Load<HostTensor<D, E>>
    for Source<D, C, S>
{
    fn load(context: &mut Context<'_>, host: HostTensor<D, E>) -> Result<Self, LoadError> {
        let share = |_: &Context<'_>, leaf: Self| Ok((leaf.clone(), leaf));
        context.share(
            |_| {
                let bytes = lay_out::<D, C, S, E>(host).into_buffer().to_vec();
                Ok(Source::new(move || {
                    Ok(HostTensor::try_from(HostBuffer::from(bytes.clone()))
                        .expect("laid-out host buffer matches leaf layout"))
                }))
            },
            share,
        )
    }
}

/// A [`Source`] leaf built from a function of its host value.
impl<'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>
    Load<&'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>> for Source<D, C, S>
{
    fn load(
        context: &mut Context<'_>,
        build: &'f dyn Fn() -> Result<HostTensor<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        Self::load(context, build()?)
    }
}

fn lay_out<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>(
    host: HostTensor<D, E>,
) -> HostTensor<D, m![{ C }, { S }]> {
    if same_layout::<E, Pair<C, S>>() {
        HostTensor::try_from(host.into_buffer())
            .expect("identical layouts have the same byte length")
    } else {
        host.into_inner().transpose::<m![{ C }, { S }]>(true).into()
    }
}

#[cfg(test)]
mod tests {
    use super::super::checkpoint::tests::{Causal, EMBED, bf16s, causal, checkpoint, host};
    use super::*;
    use crate::load;
    use crate::tensor::memory::{Hbm, Host, Memory};
    use crate::tensor::parallel::Shard;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use safetensors::Dtype;

    axes![O = 2, I = 4];

    /// One stored `[O, I]` tensor under two names: the chips of `split` split its axis `I`, a
    /// share a chip, and the chips of `copies` name no stored axis.
    #[derive(crate::load::Load)]
    struct Leaves<X: Memory> {
        split: X::Tensor<f32, m![I / 2], m![O, I % 2]>,
        copies: X::Tensor<f32, m![{ Symbol<Shard<2>> }], m![O, I]>,
    }

    #[derive(crate::load::Load)]
    struct PairParts<X: Memory> {
        left: X::Tensor<f32, m![1], m![O, I]>,
        right: X::Tensor<f32, m![1], m![O, I]>,
    }

    #[derive(crate::load::Load)]
    #[load(from = PairParts<X>)]
    struct Combined<X: Memory> {
        sum: X::Tensor<f32, m![1], m![O, I]>,
    }

    impl Load<PairParts<Host>> for Combined<Host> {
        fn load(_: &mut Context<'_>, parts: PairParts<Host>) -> Result<Self, LoadError> {
            let values: Vec<f32> = (*parts.left)
                .clone()
                .into_vec()
                .into_iter()
                .zip((*parts.right).clone().into_vec())
                .map(|(a, b)| a + b)
                .collect();
            Ok(Self {
                sum: Arc::new(HostTensor::from_vec(values)),
            })
        }
    }

    fn f32_bytes(values: &[f32; 8]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn chip_shares(values: &[f32; 8]) -> Vec<f32> {
        let w = |o: usize, i: usize| values[o * I::SIZE + i];
        (0..2)
            .flat_map(|chip| (0..2).flat_map(move |o| (0..2).map(move |j| (chip, o, j))))
            .map(|(chip, o, j)| w(o, 2 * chip + j))
            .collect()
    }

    fn chip_copies(values: &[f32; 8]) -> Vec<f32> {
        let w = |o: usize, i: usize| values[o * I::SIZE + i];
        (0..2)
            .flat_map(|_| (0..2).flat_map(|o| (0..4).map(move |i| w(o, i))))
            .collect()
    }

    fn addr<D: MaterializableScalar, C: M, S: M>(tensor: &HbmTensor<D, C, S>) -> usize {
        // SAFETY: parameters are read-only; the alias only inspects the backing address.
        unsafe { tensor.view().alias::<C, S>() }
            .into_buffer()
            .addr()
    }

    /// A checkpoint of `values`, the `[O, I]` tensor in row-major order, under both names.
    fn stored(values: &[f32; 8]) -> Checkpoint {
        let bytes = f32_bytes(values);
        let tensor = |name| (name, Dtype::F32, &[2, 4][..], bytes.clone());
        checkpoint(&[tensor("split"), tensor("copies")])
    }

    /// Every chip's values of each leaf, read back chip after chip, against the stored values
    /// indexed by chip: chip `c` holds `w[o][2c + j]` of the split leaf and all of `w` of the
    /// copies.
    fn assert_held(leaves: &Leaves<Hbm>, values: &[f32; 8], device: &mut Device) {
        let w = |o: usize, i: usize| values[o * I::SIZE + i];
        let shares: Vec<f32> = (0..2)
            .flat_map(|chip| (0..2).flat_map(move |o| (0..2).map(move |j| (chip, o, j))))
            .map(|(chip, o, j)| w(o, 2 * chip + j))
            .collect();
        let copies: Vec<f32> = (0..2)
            .flat_map(|_| (0..2).flat_map(|o| (0..4).map(move |i| w(o, i))))
            .collect();
        let held = host::<f32, m![I / 2], m![O, I % 2], m![I / 2, O, I % 2]>(&leaves.split, device);
        assert_eq!(held.into_vec(), shares);
        let held = host::<f32, m![{ Symbol<Shard<2>> }], m![O, I], m![{ Symbol<Shard<2>> }, O, I]>(
            &leaves.copies,
            device,
        );
        assert_eq!(held.into_vec(), copies);
    }

    /// A leaf whose chips split a stored axis holds each chip's share of the stored tensor on
    /// that chip, one whose chips name no stored axis the whole tensor on every chip, both when
    /// loaded and when an update writes them in place.
    #[test]
    fn each_chip_holds_its_share_or_a_copy() {
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let loaded = [0.5, -1.25, 3.0, 7.75, -2.5, 4.125, 9.0, -6.5];
        let mut leaves: Leaves<Hbm> = stored(&loaded).load(&mut device).unwrap();
        assert_held(&leaves, &loaded, &mut device);
        let written = [11.0, 12.5, -13.0, 14.25, 15.0, -16.5, 17.0, 18.75];
        load::overwrite::<Leaves<Hbm>>(&mut leaves, &stored(&written), Some(&mut device)).unwrap();
        assert_held(&leaves, &written, &mut device);
    }

    /// Host leaves stage chip shares and copies without a device, share `Arc` handles across
    /// clones and ties, and relayout computed host tensors into `m![{ C }, { S }]`.
    #[test]
    fn host_leaves_stage_shares_and_copies_and_share_tied_storage() {
        let values = [0.5, -1.25, 3.0, 7.75, -2.5, 4.125, 9.0, -6.5];
        let w = |o: usize, i: usize| values[o * I::SIZE + i];
        let expected_shares: Vec<f32> = (0..2)
            .flat_map(|chip| (0..2).flat_map(move |o| (0..2).map(move |j| (chip, o, j))))
            .map(|(chip, o, j)| w(o, 2 * chip + j))
            .collect();
        let expected_copies: Vec<f32> = (0..2)
            .flat_map(|_| (0..2).flat_map(|o| (0..4).map(move |i| w(o, i))))
            .collect();

        let leaves: Leaves<Host> = Leaves::load(&mut Context::new(None), &stored(&values)).unwrap();
        assert_eq!((*leaves.split).clone().into_vec(), expected_shares);
        assert_eq!((*leaves.copies).clone().into_vec(), expected_copies);

        let cloned: Leaves<Host> = Leaves::load(&mut Context::new(None), &leaves).unwrap();
        assert!(Arc::ptr_eq(&leaves.split, &cloned.split));
        assert!(Arc::ptr_eq(&leaves.copies, &cloned.copies));

        let borrowed: Leaves<&Host> = Leaves::load(&mut Context::new(None), &leaves).unwrap();
        assert!(Arc::ptr_eq(borrowed.split, &leaves.split));

        let computed: <Host as Memory>::Tensor<f32, m![{ Symbol<Shard<2>> }], m![O, I]> =
            Load::load(
                &mut Context::new(None),
                HostTensor::<f32, m![O, I]>::from_vec(values),
            )
            .unwrap();
        assert_eq!((*computed).clone().into_vec(), expected_copies);

        let files = causal(1.0);
        let mut tied: Causal<Host> = Causal::load(
            &mut Context::new(None),
            &Checkpoint::new(files.path(), None).unwrap(),
        )
        .unwrap();
        assert!(Arc::ptr_eq(
            &tied.model.embed_tokens.weight,
            &tied.lm_head.weight,
        ));
        let before = Arc::clone(&tied.model.embed_tokens.weight);
        let chunk = checkpoint(&[(
            "model.embed_tokens.weight",
            Dtype::BF16,
            EMBED,
            bf16s(32, 3.0),
        )]);
        load::overwrite::<Causal<Host>>(&mut tied, &chunk, None).unwrap();
        assert!(Arc::ptr_eq(
            &tied.model.embed_tokens.weight,
            &tied.lm_head.weight,
        ));
        assert!(!Arc::ptr_eq(&before, &tied.model.embed_tokens.weight));
        assert_eq!(
            (*tied.lm_head.weight).clone().into_vec(),
            vec![bf16::from_f32(3.0); 32],
        );
    }

    /// A `Host` tree uploads to `Hbm`, downloads back to `Host`, and overwrites existing `Hbm`
    /// storage in place with identical chip shares and replicated copies.
    #[test]
    fn host_leaves_upload_to_hbm_and_round_trip() {
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let loaded = [0.5, -1.25, 3.0, 7.75, -2.5, 4.125, 9.0, -6.5];
        let staged: Leaves<Host> = Leaves::load(&mut Context::new(None), &stored(&loaded)).unwrap();
        let mut on_hbm: Leaves<Hbm> =
            Leaves::load(&mut Context::new(&mut device), &staged).unwrap();
        assert_held(&on_hbm, &loaded, &mut device);

        let downloaded: Leaves<Host> =
            Leaves::load(&mut Context::new(&mut device), &on_hbm).unwrap();
        assert_eq!(
            (*downloaded.split).clone().into_vec(),
            (*staged.split).clone().into_vec(),
        );
        assert_eq!(
            (*downloaded.copies).clone().into_vec(),
            (*staged.copies).clone().into_vec(),
        );

        let written = [11.0, 12.5, -13.0, 14.25, 15.0, -16.5, 17.0, 18.75];
        let replacement: Leaves<Host> =
            Leaves::load(&mut Context::new(None), &stored(&written)).unwrap();
        <&mut HbmTensor<_, _, _> as Load<_>>::load(
            &mut Context::new(&mut device),
            (&mut on_hbm.split, &replacement.split),
        )
        .unwrap();
        <&mut HbmTensor<_, _, _> as Load<_>>::load(
            &mut Context::new(&mut device),
            (&mut on_hbm.copies, &replacement.copies),
        )
        .unwrap();
        assert_held(&on_hbm, &written, &mut device);
    }

    /// Persistent `Host` replace allocates a new `Arc` for changed leaves, shares untouched leaves
    /// via `Arc::ptr_eq`, leaves the old tree intact, and rejects partial or unexpected deltas.
    #[test]
    fn replaces_host_leaves() {
        let initial = [0.5, -1.25, 3.0, 7.75, -2.5, 4.125, 9.0, -6.5];
        let updated = [11.0, 12.5, -13.0, 14.25, 15.0, -16.5, 17.0, 18.75];
        let old: Leaves<Host> = Leaves::load(&mut Context::new(None), &stored(&initial)).unwrap();
        let delta = checkpoint(&[("split", Dtype::F32, &[2, 4], f32_bytes(&updated))]);

        let replaced: Leaves<Host> = load::replace(&old, &delta, None).unwrap();
        assert!(!Arc::ptr_eq(&old.split, &replaced.split));
        assert!(Arc::ptr_eq(&old.copies, &replaced.copies));
        assert_eq!((*replaced.split).clone().into_vec(), chip_shares(&updated));
        assert_eq!((*old.split).clone().into_vec(), chip_shares(&initial));
        assert_eq!((*old.copies).clone().into_vec(), chip_copies(&initial));

        let extra = checkpoint(&[("extra", Dtype::F32, &[2, 4], f32_bytes(&updated))]);
        assert!(matches!(
            Leaves::<Host>::load(&mut Context::new(None), (&old, &extra)),
            Err(LoadError::Unexpected(names)) if names == vec!["extra"]
        ));

        let both = checkpoint(&[
            ("left", Dtype::F32, &[2, 4], f32_bytes(&initial)),
            ("right", Dtype::F32, &[2, 4], f32_bytes(&updated)),
        ]);
        let combined: Combined<Host> = Combined::load(&mut Context::new(None), &both).unwrap();
        let kept: Combined<Host> =
            Combined::load(&mut Context::new(None), (&combined, &Checkpoint::default())).unwrap();
        assert!(Arc::ptr_eq(&combined.sum, &kept.sum));

        let partial = checkpoint(&[("left", Dtype::F32, &[2, 4], f32_bytes(&updated))]);
        assert!(matches!(
            Combined::<Host>::load(&mut Context::new(None), (&combined, &partial)),
            Err(LoadError::Missing(names)) if names == vec!["right"]
        ));

        let next = checkpoint(&[
            ("left", Dtype::F32, &[2, 4], f32_bytes(&updated)),
            ("right", Dtype::F32, &[2, 4], f32_bytes(&updated)),
        ]);
        let rebuilt: Combined<Host> =
            Combined::load(&mut Context::new(None), (&combined, &next)).unwrap();
        assert!(!Arc::ptr_eq(&combined.sum, &rebuilt.sum));
        let expected: Vec<f32> = updated.iter().map(|v| v + v).collect();
        assert_eq!((*rebuilt.sum).clone().into_vec(), expected);
    }

    /// Persistent `Host` replace on a tied model rebinds both the target and tied field to the new
    /// shared `Arc` while leaving the old tree untouched.
    #[test]
    fn replaces_tied_host() {
        let files = causal(1.0);
        let old: Causal<Host> = Causal::load(
            &mut Context::new(None),
            &Checkpoint::new(files.path(), None).unwrap(),
        )
        .unwrap();
        assert!(Arc::ptr_eq(
            &old.model.embed_tokens.weight,
            &old.lm_head.weight,
        ));

        let delta = checkpoint(&[(
            "model.embed_tokens.weight",
            Dtype::BF16,
            EMBED,
            bf16s(32, 3.0),
        )]);
        let replaced: Causal<Host> = Causal::load(&mut Context::new(None), (&old, &delta)).unwrap();

        assert!(Arc::ptr_eq(
            &replaced.model.embed_tokens.weight,
            &replaced.lm_head.weight,
        ));
        assert!(!Arc::ptr_eq(
            &old.model.embed_tokens.weight,
            &replaced.model.embed_tokens.weight,
        ));
        assert!(Arc::ptr_eq(&old.model.epsilon, &replaced.model.epsilon));
        assert_eq!(
            (*replaced.lm_head.weight).clone().into_vec(),
            vec![bf16::from_f32(3.0); 32],
        );
        assert_eq!(
            (*old.model.embed_tokens.weight).clone().into_vec(),
            vec![bf16::from_f32(1.0); 32],
        );
        assert_eq!(
            (*old.lm_head.weight).clone().into_vec(),
            vec![bf16::from_f32(1.0); 32],
        );
    }

    /// Persistent `Hbm` replace allocates new device storage for changed leaves and aliases
    /// untouched leaves at their exact HBM address while keeping the old tree intact.
    #[test]
    fn replaces_hbm_leaves() {
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let initial = [0.5, -1.25, 3.0, 7.75, -2.5, 4.125, 9.0, -6.5];
        let updated = [11.0, 12.5, -13.0, 14.25, 15.0, -16.5, 17.0, 18.75];
        let old: Leaves<Hbm> = stored(&initial).load(&mut device).unwrap();
        let old_split = addr(&old.split);
        let old_copies = addr(&old.copies);

        let delta = checkpoint(&[("split", Dtype::F32, &[2, 4], f32_bytes(&updated))]);
        let replaced: Leaves<Hbm> = load::replace(&old, &delta, Some(&mut device)).unwrap();

        assert_ne!(addr(&replaced.split), old_split);
        assert_eq!(addr(&replaced.copies), old_copies);
        assert_held(&old, &initial, &mut device);

        let split =
            host::<f32, m![I / 2], m![O, I % 2], m![I / 2, O, I % 2]>(&replaced.split, &mut device);
        assert_eq!(split.into_vec(), chip_shares(&updated));
        let copies = host::<f32, m![{ Symbol<Shard<2>> }], m![O, I], m![{ Symbol<Shard<2>> }, O, I]>(
            &replaced.copies,
            &mut device,
        );
        assert_eq!(copies.into_vec(), chip_copies(&initial));
    }
}
