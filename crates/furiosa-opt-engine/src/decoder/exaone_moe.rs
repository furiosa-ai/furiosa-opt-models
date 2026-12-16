//! K-EXAONE on four chips. Each chip stores two KV heads. A call stages one set of
//! physical cache addresses for the full history and another for the sliding window.
//! Both attend through the current token, even in the middle of a prompt chunk.

use super::{Batch, CacheSpec, Decoder, Group, Kind, Limits, Output, Pool, Rows, Table};
use crate::{Tiling, forward_four};
use furiosa_opt_models::Module;
use furiosa_opt_models::models::decoder::attention::exaone_moe::{
    Cache, Chips, DEPTH, ForCausalLM, Hidden, Input, Segmented, Tokens, Windows,
};
use furiosa_opt_models::ops::attention::gqa::{Cache as Span, Pages};
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::rotary::Rotation;
use furiosa_opt_models::tensor::{axis::Rows as Count, cache::Block, memory::alias};
use furiosa_opt_std::prelude::*;
use std::{convert::Infallible, io, marker::PhantomData};

mod plan;

use plan::{Layer, Plan, reads};

/// The engine dispatches the prompt and decode widths compiled for the four-chip tree.
/// A prompt normally keeps only its final row. Earlier chunks may return no rows.
impl<E, H> Decoder for ForCausalLM<E, H>
where
    Self: DeviceSend + Send + Sync,
    for<'a, 'b> Self: Module<&'a Input<Count<1>>, (), &'b mut Cache, Output = Tokens<Count<1>>>
        + Module<&'a Input<Count<4>>, (), &'b mut Cache, Output = Tokens<Count<4>>>
        + Module<&'a Input<Count<16>>, (), &'b mut Cache, Output = Tokens<Count<16>>>
        + Module<&'a Input<Count<256>, Count<1>>, (), &'b mut Cache, Output = Tokens<Count<1>>>
        + Module<&'a Input<Count<256>, Count<2>>, (), &'b mut Cache, Output = Tokens<Count<2>>>
        + Module<&'a Input<Count<128>>, (), &'b mut Cache, Output = Tokens<Count<128>>>
        + Module<
            &'a Segmented<Count<16>, 8, Count<128>>,
            (),
            &'b mut Cache,
            Output = Tokens<Count<16>>,
        > + Module<&'a Segmented<Count<1>, 4>, (), &'b mut Cache, Output = Tokens<Count<1>>>
        + Module<&'a Segmented<Count<4>>, (), &'b mut Cache, Output = Tokens<Count<4>>>
        + Module<&'a Input<Count<128>, Count<1>>, (), &'b mut Cache, Output = Tokens<Count<1>>>,
{
    const CHIPS: usize = Chips::SIZE;
    const BATCH_INVARIANT: bool = false;
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Cache;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        Limits {
            window: Windows::SIZE * Span::SIZE,
            rows: 1024,
            prompt_slots: None,
            cache: CacheSpec {
                pools: vec![Pool {
                    block: Block::SIZE,
                    bytes: Layer::BLOCK_STRIDE as usize,
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: 0..DEPTH,
                    kind: Kind::Paged,
                    window: None,
                }],
            },
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Cache> {
        let layers = storage
            .iter()
            .map(|layer| Layer::from_buffers([layer.alias(..).map_err(io::Error::other)?]))
            .collect::<io::Result<Vec<_>>>()?;
        layers
            .try_into()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "expected 48 KV layers"))
    }

    async fn call(
        &self,
        device: &mut Device,
        layers: &mut Cache,
        batch: Batch<'_, Infallible>,
        tiling: Tiling,
    ) -> io::Result<Self::Output> {
        if tiling == Tiling::Fixed {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "K-EXAONE only serves adaptive tiling",
            ));
        }
        let (segments, blocks) = batch.row_segments(0);
        let plan = (&segments[..], blocks);
        match (segments.len(), batch.kept().len()) {
            (1, _) => call::<Count<1>, Count<1>, _>(self, device, layers, &batch, plan).await,
            (4, _) => call::<Count<4>, Count<4>, _>(self, device, layers, &batch, plan).await,
            (16, _) => call::<Count<16>, Count<16>, _>(self, device, layers, &batch, plan).await,
            (1024, 0..=1) => {
                combined::<Count<1024>, Count<1>, 4, Count<256>, _>(
                    self, device, layers, &batch, plan,
                )
                .await
            }
            (1024, 2..=16) => {
                combined::<Count<1024>, Count<16>, 8, Count<128>, _>(
                    self, device, layers, &batch, plan,
                )
                .await
            }
            (512, 0..=4) => {
                combined::<Count<512>, Count<4>, 2, Count<256>, _>(
                    self, device, layers, &batch, plan,
                )
                .await
            }
            (256, 2) => call::<Count<256>, Count<2>, _>(self, device, layers, &batch, plan).await,
            (256, 0..=1) => {
                call::<Count<256>, Count<1>, _>(self, device, layers, &batch, plan).await
            }
            (128, 128) => {
                call::<Count<128>, Count<128>, _>(self, device, layers, &batch, plan).await
            }
            (128, 0..=1) => {
                call::<Count<128>, Count<1>, _>(self, device, layers, &batch, plan).await
            }
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "K-EXAONE supports 1, 4, 16 rows or 128/256/512/1024 rows keeping at most one/two/four/sixteen respectively, or all 128 rows for verification",
            )),
        }
    }
}

/// Maximum words of the compact block tables of one call, including a full final window.
#[derive(Debug, Clone)]
struct Tables<R>(PhantomData<R>);
impl<R: AxisName> AxisName for Tables<R> {
    const NAME: Ident = Ident::new("Tables");
    const SIZE: usize = R::SIZE * Windows::SIZE * BlockIndex::SIZE;
}

async fn call<R: AxisName, K: AxisName, M>(
    model: &M,
    device: &mut Device,
    cache: &mut Cache,
    batch: &Batch<'_, Infallible>,
    plan: Plan<'_>,
) -> io::Result<Rows<i32, m![1]>>
where
    M: DeviceSend + Sync,
    for<'a, 'b> M: Module<&'a Input<R, K>, (), &'b mut Cache, Output = Tokens<K>>,
{
    let reads = reads::<K>(plan, batch.kept());
    let (staged, views) = batch
        .stage::<R, Tables<R>, Chips>(device, &reads, (0, Table::Blocks))
        .await?;
    let input = operands::<R, K>(alias(&staged.tokens, ..)?, &mut views.into_iter())?;
    // Each chip writes its own identical greedy tokens. Use local storage so the next call
    // can consume them without a peer-memory fence.
    let storage = HbmBuffer::alloc(device, K::SIZE * size_of::<i32>()).map_err(io::Error::other)?;
    let mut output = alias(&storage, ..)?;
    launch(forward_four, (device, model, (), cache, &input))
        .output(&mut output)
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)?;
    Rows::new(&storage, 0..batch.kept().len())
}

fn pages<R: AxisName, W: AxisName>(
    next: &mut impl FnMut() -> HbmBuffer,
) -> io::Result<Pages<R, W, Chips>> {
    Ok(Pages {
        table: alias(&next(), ..)?,
        lengths: alias(&next(), ..)?,
        bias: alias(&next(), ..)?,
        rest: alias(&next(), ..)?,
    })
}

fn operands<R: AxisName, K: AxisName>(
    ids: Tokens<R>,
    views: &mut impl Iterator<Item = HbmBuffer>,
) -> io::Result<Input<R, K>> {
    let mut next = || views.next().expect("one view per staged operand");
    Ok(Input {
        ids,
        rotation: Rotation {
            low: alias(&next(), ..)?,
            high: alias(&next(), ..)?,
        },
        slots: alias(&next(), ..)?,
        keep: alias(&next(), ..)?,
        sliding: pages(&mut next)?,
        full: pages(&mut next)?,
        shared_prefix: alias(&next(), ..)?,
        shared_local_prefix: alias(&next(), ..)?,
    })
}

/// The attention chunks keep independent per-row histories. Token indices
/// sent to the final gather refer to the concatenation in original row order.
async fn combined<Full: AxisName, K: AxisName, const N: usize, Tile: AxisName, M>(
    model: &M,
    device: &mut Device,
    cache: &mut Cache,
    batch: &Batch<'_, Infallible>,
    (segments, blocks): Plan<'_>,
) -> io::Result<Rows<i32, m![1]>>
where
    M: DeviceSend + Sync,
    for<'a, 'b> M: Module<&'a Segmented<K, N, Tile>, (), &'b mut Cache, Output = Tokens<K>>,
{
    const {
        assert!(Full::SIZE == N * Tile::SIZE);
    }
    let mut reads: Vec<_> = segments
        .chunks_exact(Tile::SIZE)
        .flat_map(|half| reads::<Count<1>>((half, blocks), &[]))
        .collect();
    let mut selected = vec![0; K::SIZE];
    for (&index, offset) in batch.kept().iter().zip(&mut selected) {
        *offset = (index * Hidden::SIZE * size_of::<bf16>()) as i32;
    }
    reads.push((selected, K::SIZE));
    let (staged, views) = batch
        .stage::<Full, Tables<Full>, Chips>(device, &reads, (0, Table::Blocks))
        .await?;
    let mut views = views.into_iter();
    let split = Tile::SIZE * size_of::<i32>();
    let chunks = (0..N)
        .map(|index| {
            operands(
                alias(&staged.tokens, index * split..(index + 1) * split)?,
                &mut views,
            )
        })
        .collect::<io::Result<Vec<_>>>()?;
    let input = Segmented::<K, N, Tile> {
        chunks: chunks.try_into().unwrap_or_else(|_| unreachable!()),
        keep: alias(&views.next().expect("one selection array"), ..)?,
    };
    let storage = HbmBuffer::alloc(device, K::SIZE * size_of::<i32>()).map_err(io::Error::other)?;
    let mut output = alias(&storage, ..)?;
    launch(forward_four, (device, model, (), cache, &input))
        .output(&mut output)
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)?;
    Rows::new(&storage, 0..batch.kept().len())
}
