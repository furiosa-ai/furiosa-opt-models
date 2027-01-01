//! Paged attention over a launch's host-packed work: the rows from row 0 attended one at a time
//! as work items over the pool, then the prompt chunks after them over the pool's committed history
//! and the chunks' own keys and values.
//!
//! - [`Work`] is what the host packs and stages for a launch; [`Work::read`] reads its counts once
//!   at the launch's start into the [`Context`] every layer borrows.
//! - Attention only reads: the step writes the item rows' keys and values before it, and the
//!   chunks' rows wherever its schedule puts the cache stage.
//! - The catalog's sequential layer has written every row's keys and values when it attends, so
//!   its host packs every row as an item; a step whose history retains the launch's own keys and
//!   values also attends prompt chunks.

use crate::functional::attention;
pub use crate::functional::attention::Heads;
use crate::functional::attention::ScaledDotProductAttention;
use crate::functional::attention::gqa::Attended;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Blocks, Layer};
use crate::tensor::{Chip, alloc, live::Live, prelude::*, view};
pub use causal::{CausalChunkMasks, CausalChunkPages};
use gqa::items::Shape;
pub use gqa::items::{
    GroupTile, Items, ItemsShape, ReachRows, Records, SINKS, Tiled, Waves, WideTime64, WideTime128,
    packed, slots, wide,
};
use std::marker::PhantomData;

mod append;
pub mod causal;
pub mod chunks;
pub(crate) mod gqa {
    use super::*;
    use crate::functional::embedding::gather::{Prefix, Read};
    use crate::tensor::cache::{Block, KeyValue};

    pub(crate) mod items;
}

/// How a launch's heads score their keys: every pass over a row of them multiplies its scores alike.
pub(crate) struct Scoring<Heads, Groups, Head> {
    pub(crate) heads: PhantomData<(Heads, Groups, Head)>,
    pub(crate) scale: f32,
}

/// A launch's attention work as its host packed it: heads of `Head` channels, `G` to each of
/// `KvHeads`, items within `Waves` wide waves and at most `Sequences` prompt chunks, each over at
/// most `W` 512-key windows of history.
#[derive(DeviceSend)]
pub struct Work<
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
> {
    /// The rows from row 0, each attended over its own history in the pool.
    pub items: Items<KvHeads, G, Head, Waves>,
    /// The prompt chunks after them.
    pub chunks: chunks::Invocation<Sequences, W>,
}

/// A launch's [`Work`] as its layers borrow it, with the counts its loops run read once.
pub struct Context<
    'a,
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    R,
> {
    pub(crate) work: &'a Work<Sequences, KvHeads, G, Head, Waves, W>,
    pub(crate) items: Live<(), R>,
    pub(crate) shape: Shape,
    pub(crate) chunks: usize,
}

impl<
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
> Work<Sequences, KvHeads, G, Head, Waves, W>
{
    /// Bytes of each allocation the sequential layer's attention makes as it attends a layer of
    /// `R` rows: its query and attended rows, and its items' outputs.
    pub const fn scratch<R: AxisName>() -> [usize; 4] {
        let rows = <m![{ Symbol<Sinked<R>> }, KvHeads, G, Head]>::SIZE * size_of::<bf16>();
        let [outputs, scales] = Items::<KvHeads, G, Head, Waves>::SCRATCH;
        [rows, rows, outputs, scales]
    }

    /// The work as a launch's layers read it: a read of launch metadata holds the command issue
    /// until the DMA queue drains, so a launch reads these at its start, once.
    pub fn read<R: AxisName>(&self) -> Context<'_, Sequences, KvHeads, G, Head, Waves, W, R> {
        let chunks = self.chunks.live.extent::<m![Sequences]>();
        Context {
            work: self,
            items: Live::<(), R>::read(self.items.rows()),
            shape: self.items.shape(),
            chunks,
        }
    }
}

impl<
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    R,
> Context<'_, Sequences, KvHeads, G, Head, Waves, W, R>
{
    /// The rows attended as items, from row 0.
    pub fn items(&self) -> Live<(), R> {
        self.items
    }
}

/// The history a scheduled step attends: the layer's range of the pool of committed and item
/// rows' keys and values, and the launch rows' as the projection retains them.
pub struct Retained<'a, Reach: AxisName, Heads: AxisName, Head: AxisName> {
    pub pool: Layer<&'a Blocks<Heads, Head>>,
    pub key: &'a HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
    pub value: &'a HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
}

/// A launch's query rows of each (KV head, group) and the rows attention returns.
pub(crate) type Rows<Reach, Heads, Groups, Head> =
    HbmTensor<bf16, Chip, m![Reach, Heads, Groups, Head]>;

axes![Physical = 256, Slot = 2];

/// The rows of `R` with the items' sinks after them, as the items address them in HBM.
#[derive(Clone, Debug)]
struct Sinked<R>(PhantomData<R>);

/// The attended rows of `R` and the sinks after them, each row's group tiles in turn.
type TileMajor<R, Heads, Groups, Head> = HbmTensor<
    bf16,
    Chip,
    m![
        R # ({ Symbol<Sinked<R>> }),
        Groups / ({ Symbol<GroupTile<Groups>> }),
        Heads,
        Groups % ({ Symbol<GroupTile<Groups>> }),
        Head
    ],
>;

/// The query rows of [`TileMajor`], whose write leaves the sinks as they are.
type TileMajorMut<'a, R, Heads, Groups, Head> = HbmTensorViewMut<
    'a,
    bf16,
    Chip,
    m![
        R #{!} ({ Symbol<Sinked<R>> }),
        Groups / ({ Symbol<GroupTile<Groups>> }),
        Heads,
        Groups % ({ Symbol<GroupTile<Groups>> }),
        Head
    ],
>;

impl<R: AxisName> AxisName for Sinked<R> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = R::SIZE + SINKS;
}

/// Multi-layer paged KV cache pool carrying a per-layer block stride.
pub struct LayerPool<'a, Heads: AxisName, Head: AxisName, D: Scalar = bf16, Chips: M = Chip> {
    pub blocks: &'a mut Blocks<Heads, Head, crate::tensor::cache::Block, D, Chips>,
    pub stride: usize,
}

/// Multi-layer paged KV cache handle threaded by value through scheduled `Scatter` and attention.
pub struct Cache<'a, Heads: AxisName, Head: AxisName, Reach: AxisName, Cap: AxisName> {
    pub blocks: &'a mut Blocks<Heads, Head>,
    pub slots: &'a HbmTensor<i32, Chip, m![Reach]>,
    pub rows: Live<(), Cap>,
    pub stride: usize,
}

/// Every live row attends its visible keys into `attended`, items over the pool, chunks also over
/// their retained keys and values; `boundary` runs once the last history is in flight.
impl<
    Reach: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    L: AxisName,
    H,
> ScaledDotProductAttention
    for (
        &Rows<Reach, Heads, Groups, Head>,
        &Retained<'_, Reach, Heads, Head>,
        &Context<'_, Sequences, Heads, Groups, Head, Waves, W, L>,
        &mut H,
        &mut Rows<Reach, Heads, Groups, Head>,
        f32,
    )
where
    H: FnMut(&mut Device),
{
    type Output = ();

    #[inline(always)]
    fn execute(self, context: &mut Device) {
        let (query, history, work, boundary, attended, scale) = self;
        let attention = Scoring {
            heads: PhantomData,
            scale,
        };
        attention.items(
            &mut *context,
            (
                query,
                (&work.work.items, work.shape, history.pool),
                &mut *attended,
                &mut *boundary,
            ),
        );
        // The chunks run `boundary` only when no item did.
        let idle = (Reach::SIZE - work.items.rows()) / Reach::SIZE;
        attention.chunks(
            context,
            (
                (query, history.key, history.value),
                (&work.work.chunks, work.chunks),
                history.pool,
                attended,
                (boundary, idle),
            ),
        );
    }
}

/// The heads of each live row of `R`, as the catalog's projection leaves them, attend as items over
/// the pool the layer's cache stage wrote them to.
impl<
    R: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
> ScaledDotProductAttention
    for (
        &Live<attention::Heads<R, Heads, Groups, Head>, R>,
        Layer<&Blocks<Heads, Head>>,
        &Context<'_, Sequences, Heads, Groups, Head, Waves, W, R>,
        f32,
    )
{
    type Output = Live<Attended<R, Heads, Groups, Head>, R>;

    #[inline(always)]
    fn execute(self, context: &mut Device) -> Self::Output {
        let (query, pool, work, scale) = self;
        let attention = Scoring {
            heads: PhantomData,
            scale,
        };
        let mut rows = alloc::<Rows<Tiled<Sinked<R>, Groups>, Heads, GroupTile<Groups>, Head>>();
        let queries: TileMajorMut<'_, R, Heads, Groups, Head> = view::relabel(rows.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(context, (query.value().view(), queries));
        let mut attended =
            alloc::<Rows<Tiled<Sinked<R>, Groups>, Heads, GroupTile<Groups>, Head>>();
        attention.items(
            &mut *context,
            (
                &rows,
                (&work.work.items, work.shape, pool),
                &mut attended,
                &mut |_: &mut Device| {},
            ),
        );
        let attended: TileMajor<R, Heads, Groups, Head> = view::relabel(attended);
        query.with(contramap::<
            DmTensor<_, _, _, _, _>,
            { Transport::Tdma },
            (),
            _,
        >(context, &attended))
    }
}
