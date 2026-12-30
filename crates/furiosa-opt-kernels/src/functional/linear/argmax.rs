//! Indexed reductions over explicitly supplied device operands.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::functional::activation::elementwise;
use crate::functional::linear::Groups;
use crate::functional::linear::stream::{
    self, Block, Column, Columns, Logits, PassRows, land_columns,
};
use crate::functional::scalar;
use crate::primitives::contramap::ClusterSwap;
use crate::primitives::hardware::layout::Single;
use crate::primitives::hardware::layout::{BroadcastClusters as Cluster, RowGroups as Layout};
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::{Along, Down, Everywhere};
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;

/// Max-reduce nonnegative weights into zero-initialized output bins.
/// An index of -1 excludes that row; other indices must be in 0..Bins::SIZE.
#[derive(DeviceSend)]
pub struct ScatterMax<Bins>(pub PhantomData<Bins>);

impl<Bins> Clone for ScatterMax<Bins> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Bins> Copy for ScatterMax<Bins> {}

impl<Bins: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<f32, Chips, m![Rows, Single]>,
        &HbmTensor<i32, Chips, m![Rows]>,
    )> for ScatterMax<Bins>
{
    type Output = HbmTensor<f32, Chips, m![Single, Bins]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<f32, Chips, m![Rows, Single]>,
            &HbmTensor<i32, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU max reduction by output-bin index, excluding -1 rows")
    }
}

impl<Bins: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&(
        HbmTensor<f32, Chips, m![Rows, Single]>,
        HbmTensor<i32, Chips, m![Rows]>,
    )> for ScatterMax<Bins>
{
    type Output = HbmTensor<f32, Chips, m![Single, Bins]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, indices): &(
            HbmTensor<f32, Chips, m![Rows, Single]>,
            HbmTensor<i32, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        self.forward(device, (weights, indices))
    }
}

type Segment<V> = Symbol<Part<V>>;
type Window<V> = Symbol<Extent<V>>;
type Slices<V> = m![V % ({ Window<V> }) / ({ Segment<V> }) # 256];
pub type Elements<V> = m![V / ({ Window<V> }), V % ({ Segment<V> })];
type Time<V> = m![V / ({ Window<V> }), V % ({ Segment<V> }) / 8];
type Rows<D, V, Chips = Chip> = DmTensor<D, Chips, Cluster, Slices<V>, Elements<V>>;
type Reduced<D, Chips = Chip> = DmTensor<D, Chips, Cluster, m![1 # 256], m![1 # 8]>;

/// First maximum of a finite vocabulary vector, or of each row's candidates over a projection's
/// passes; ties choose the lowest index. The index tensor is bound once.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Argmax<V: AxisName, Chips: M = Chip, Indices = HbmTensor<i32, Chips, m![V]>> {
    /// Reversed token IDs V::SIZE - 1 - token; larger ranks choose the first tied index.
    pub indices: Indices,
    pub vocabulary: PhantomData<fn() -> (V, Chips)>,
}

impl<V: AxisName, Chips: M, Indices> Argmax<V, Chips, Indices> {
    pub const fn new(indices: Indices) -> Self {
        Self {
            indices,
            vocabulary: PhantomData,
        }
    }
}

impl<V: AxisName, Chips: M + 'static, Indices: Borrow<HbmTensor<i32, Chips, m![V]>>>
    Argmax<V, Chips, Indices>
{
    /// This argmax with its ranks in data memory, as columns a projection's passes read.
    pub(crate) fn to_dm<Hidden: AxisName>(
        &self,
        device: &mut Device,
    ) -> Argmax<V, Chips, Columns<Hidden, V, i32, Chips>> {
        Argmax::new(land_columns(device, self.indices.borrow()))
    }
}

impl<V: AxisName, Chip: M> Module<&HbmTensor<bf16, Chip, m![V]>> for Argmax<V, Chip> {
    type Output = HbmTensor<i32, Chip, m![1 # 4]>;

    fn forward(&self, device: &mut Device, logits: &HbmTensor<bf16, Chip, m![V]>) -> Self::Output {
        let logits = contramap::<Rows<bf16, V, Chip>, { Transport::Tdma }, (), _>(device, logits);
        type Order<V> = Packets<Time<V>, m![V % 8]>;
        type Whole<V> = Along<V, Order<V>, m![1], m![1 # 8], Everywhere>;
        let maximum = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Reduced<f32, Chip>, Whole<V>>::on(
                |logit| logit.narrow(),
                |maximum| maximum.pad(),
            ),
            logits.view(),
        );
        // Every reduced slice holds the same scalar; restore the original slice labels.
        let maximum: DmTensor<f32, Chip, Cluster, Slices<V>, m![1 # 8]> =
            // SAFETY: every slice the reduction joined holds the same scalar.
            unsafe { maximum.reshape() };
        let maximum = scalar::register(device, &maximum);
        // Canonicalize -0 so equal signed zeros obey the same first-index rule.
        let shifted = map(
            &mut *device,
            Map::<Rows<f32, V, Chip>, Order<V>>::on(|logit| {
                logit.narrow().sub(&maximum).widen().plus(0.0_f32)
            }),
            logits.view(),
        );
        let indices =
            contramap::<Rows<i32, V, Chip>, { Transport::Tdma }, (), _>(device, &self.indices);
        let indices = contramap::<
            VrfTensor<i32, Chip, Cluster, Slices<V>, Elements<V>>,
            { Transport::Direct(Tu::Sub) },
            Order<V>,
            _,
        >(&mut *device, indices.view());
        // Zero differences rank by reverse index. Negative differences remain negative even
        // after adding the largest index, including a subtraction that overflows to -infinity.
        let ranked = map(
            &mut *device,
            Map::<Rows<i32, V, Chip>, Order<V>>::on(|difference| {
                difference.bits().add_sat(&indices)
            }),
            shifted.view(),
        );
        let rank = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Reduced<i32, Chip>, Whole<V>>::words(
                |rank| rank.narrow(),
                |rank| rank.pad(),
            ),
            ranked.view(),
        );
        let token = map(
            &mut *device,
            Map::<
                DmTensor<i32, Chip, Cluster, m![1 # 256], m![1 # 4]>,
                Packets<m![1], m![1 # 8], m![1 # 4]>,
            >::words(|rank| rank.rsub(const { V::SIZE as i32 - 1 })),
            rank.view(),
        );
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &token)
    }
}

/// Each row's token in one slice of the first cluster, as the candidates' selection leaves it.
pub type Selected<Rows, Chips = Chip> =
    DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![Rows # ({ Symbol<Selection<Rows>> })]>;

/// A row's token cells: several rows keep each group's eight token lanes, the cells the selection
/// leaves its tokens in, so it returns those cells in place.
#[derive(Debug, Clone)]
pub struct Selection<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for Selection<Rows> {
    const NAME: Ident = Rows::NAME;

    const SIZE: usize = if Rows::SIZE < 2 {
        2
    } else {
        <Groups<Rows> as M>::SIZE * 8
    };
}

type P<Hidden, V> = m![V % ({ PassRows<Hidden, V> })];
type Index<Hidden, V> = m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })];
type Lanes<Rows> = m![{ Layout<Rows>::Lanes } # 8];

/// The rows' lanes, a group a packet.
type OfRows<Rows> = Packets<Groups<Rows>, Lanes<Rows>>;
/// Each row's fold over its `Count` summaries, the rows of `Batch` at a time.
type OverSummaries<V, Count, Batch, Rows> =
    Down<V, Packets<m![{ Batch }, { Count }], Lanes<Rows>>, Batch, Lanes<Rows>>;

#[derive(Clone, Debug)]
struct BatchSize<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BatchSize<Rows> {
    const NAME: Ident = Ident::new("BatchSize");

    const SIZE: usize = if Rows::SIZE <= 64 {
        <Groups<Rows> as M>::SIZE
    } else {
        8
    };
}

type Batch<Rows> = m![{ Groups<Rows> } % ({ Symbol<BatchSize<Rows>> })];

/// Takes every logit difference of at least 2^-100 in magnitude past -2^26, where the exponential
/// is 0: a smaller nonzero difference needs logits below 2^-76.
const SCALE: f32 = 1.0e38;
type Batches<Rows> = m![{ Groups<Rows> } / ({ Symbol<BatchSize<Rows>> })];

/// Each row's `Count` summaries in every slice of `Slices`.
type Summaries<Chips, D, V, Count, Slices, Rows> = DmTensor<
    D,
    Chips,
    stream::Cluster<V>,
    Slices,
    m![{ Count }, { Groups<Rows> }, { Lanes<Rows> }],
>;
/// Each row's one summary in every slice of `Slices`.
type Summary<Chips, D, V, Slices, Rows> =
    DmTensor<D, Chips, stream::Cluster<V>, Slices, m![{ Groups<Rows> }, { Lanes<Rows> }]>;
type Stored<Chips, D, Hidden, V, Rows> =
    Summaries<Chips, D, V, Index<Hidden, V>, stream::Reduced<Hidden, V>, Rows>;
/// One cluster's vocabulary groups.
type Blocks<Hidden, V> = m![V % (V / 2) / ({ Block<Hidden, V> })];

/// Every group's row summaries, in one slice of each cluster.
type Gathered<Chips, D, Hidden, V, Rows> =
    Summaries<Chips, D, V, Blocks<Hidden, V>, m![1 # 256], Rows>;
type Global<Chips, D, V, Rows> = Summary<Chips, D, V, m![1 # 256], Rows>;

/// Each row's maximum and the rank of its first token in every pass of a vocabulary projection, as
/// the projection's passes push them; the argmax that made them selects among them.
pub struct Candidates<'a, Hidden: AxisName, V: AxisName, Rows: AxisName, Chips: M + 'static = Chip>
{
    indices: &'a Columns<Hidden, V, i32, Chips>,
    maximum: Stored<Chips, f32, Hidden, V, Rows>,
    rank: Stored<Chips, i32, Hidden, V, Rows>,
}

impl<Hidden: AxisName, V: AxisName, Rows: AxisName, Chips: M + 'static>
    Candidates<'_, Hidden, V, Rows, Chips>
{
    /// Pass `at`'s maxima and the ranks of their first tokens, kept in the pass's slot.
    pub(crate) fn push(
        &mut self,
        context: &mut Device,
        logits: &Logits<Hidden, V, Rows, Chips>,
        at: usize,
    ) {
        let candidates = self;
        let iota = candidates
            .indices
            .view()
            .tile::<Index<Hidden, V>, 1, Column<Hidden, V>>(at);
        // Two lane halves remain in the reduction, of an eight-slot accumulator; the tensor unit
        // commits both summaries to their pass's slots, leaving DMA to the weight stream.
        type Slot<Hidden, V, Rows> =
            m![1 #{!} ({ Index<Hidden, V> }), { Groups<Rows> }, { Lanes<Rows> }];
        type Kept<Chips, D, Hidden, V, Rows> = DmTensor<
            D,
            Chips,
            stream::Cluster<V>,
            stream::Reduced<Hidden, V>,
            Slot<Hidden, V, Rows>,
        >;
        type OverPass<Hidden, V, Rows> = OverSummaries<V, P<Hidden, V>, Groups<Rows>, Rows>;
        reduce(&mut *context, Reduce::<
            { ReduceOp::Max },
            Kept<Chips, f32, Hidden, V, Rows>,
            OverPass<Hidden, V, Rows>,
        >::on(
            |logit| logit.narrow(),
            |maximum| maximum.widen(),
        ), (
                logits.view(),
                candidates
                    .maximum
                    .view_mut()
                    .tile::<Index<Hidden, V>, 1, Slot<Hidden, V, Rows>>(at),
            ));
        let maximum = contramap::<VrfTensor<
                f32,
                Chips,
                stream::Cluster<V>,
                stream::Reduced<Hidden, V>,
                m![{ Groups<Rows> }, { Lanes<Rows> }],
            >, { Transport::Direct(Tu::Sub) }, OfRows<Rows>, _>(&mut *context, candidates.maximum.view().tile::<Index<Hidden, V>, 1,
                m![1 # ({ Index<Hidden, V> }), { Groups<Rows> }, { Lanes<Rows> }],
            >(at));
        // The token numbers as floats, the factor of a row's maxima below.
        type OfTokens<Hidden, V> = Packets<m![{ P<Hidden, V> } / 8], m![V % 8]>;
        let numbers = map(
            &mut *context,
            Map::<
                DmTensor<f32, Chips, stream::Cluster<V>, stream::Reduced<Hidden, V>, P<Hidden, V>>,
                OfTokens<Hidden, V>,
            >::words(|token| token.from_fixed(31)),
            iota,
        );
        let numbers = contramap::<
            VrfTensor<f32, Chips, stream::Cluster<V>, stream::Reduced<Hidden, V>, P<Hidden, V>>,
            { Transport::Direct(Tu::Sub) },
            OfTokens<Hidden, V>,
            _,
        >(&mut *context, numbers.view());
        // Only a maximum's difference is zero, the scale taking the rest past -2^26 or to -inf: exp
        // is 1 at the maxima, 0 elsewhere, and its largest token-number product is the first's.
        reduce(context, Reduce::<
            { ReduceOp::Max },
            Kept<Chips, i32, Hidden, V, Rows>,
            OverPass<Hidden, V, Rows>,
        >::on(
            |logit| {
                logit
                    .narrow()
                    .sub(&maximum)
                    .mul(SCALE)
                    .exp()
                    .mul1(&numbers)
            },
            |rank| rank.widen().to_fixed(31),
        ), (
                logits.view(),
                candidates
                    .rank
                    .view_mut()
                    .tile::<Index<Hidden, V>, 1, Slot<Hidden, V, Rows>>(at),
            ));
    }
}

impl<V: AxisName, Hidden: AxisName, Chips: M + 'static>
    Argmax<V, Chips, Columns<Hidden, V, i32, Chips>>
{
    /// Empty candidates of `Rows` rows, for a projection's passes to push.
    pub fn candidates<Rows: AxisName>(&self) -> Candidates<'_, Hidden, V, Rows, Chips> {
        Candidates {
            indices: &self.indices,
            maximum: DmTensor::new(),
            rank: DmTensor::new(),
        }
    }
}

/// Each row's first maximum over every pass's candidates.
impl<Hidden: AxisName, V: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<Candidates<'_, Hidden, V, Rows, Chips>>
    for Argmax<V, Chips, Columns<Hidden, V, i32, Chips>>
{
    type Output = Selected<Rows, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        candidates: Candidates<'_, Hidden, V, Rows, Chips>,
    ) -> Self::Output {
        // Tensor-unit operations run on one live slice per vocabulary group, where each group
        // settles its maximum and rank; tensor DMA gathers the summaries to fold per cluster.
        let local = reduce(
            &mut *context,
            Reduce::<
                { ReduceOp::Max },
                Summary<Chips, f32, V, stream::Reduced<Hidden, V>, Rows>,
                OverSummaries<V, Index<Hidden, V>, Groups<Rows>, Rows>,
            >::on(|maximum| maximum.narrow(), |maximum| maximum.widen()),
            candidates.maximum.view(),
        );
        let rank = tied_rank::<V, Index<Hidden, V>, stream::Reduced<Hidden, V>, Rows, _>(
            context,
            (&candidates.rank, &candidates.maximum, &local),
        );
        // The groups' maxima and ranks move to one slice of each cluster.
        let mut maxima: Gathered<Chips, f32, Hidden, V, Rows> = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(context, (local.view(), maxima.view_mut()));
        let mut ranks: Gathered<Chips, i32, Hidden, V, Rows> = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(context, (rank.view(), ranks.view_mut()));
        let maximum = reduce(
            &mut *context,
            Reduce::<
                { ReduceOp::Max },
                Global<Chips, f32, V, Rows>,
                OverSummaries<V, Blocks<Hidden, V>, Groups<Rows>, Rows>,
            >::on(|maximum| maximum.narrow(), |maximum| maximum.widen()),
            maxima.view(),
        );
        let other = contramap::<Global<Chips, f32, V, Rows>, { Transport::Tdma }, ClusterSwap, _>(
            context, &maximum,
        );
        let other = contramap::<
            VrfTensor<
                f32,
                Chips,
                stream::Cluster<V>,
                m![1 # 256],
                m![{ Groups<Rows> }, { Lanes<Rows> }],
            >,
            { Transport::Direct(Tu::Sub) },
            OfRows<Rows>,
            _,
        >(&mut *context, other.view());
        let maximum = map(
            &mut *context,
            Map::<Global<Chips, f32, V, Rows>, OfRows<Rows>>::on(|x| x.max(&other)),
            maximum.view(),
        );
        let rank = tied_rank::<V, Blocks<Hidden, V>, m![1 # 256], Rows, _>(
            context,
            (&ranks, &maxima, &maximum),
        );
        let other = contramap::<Global<Chips, i32, V, Rows>, { Transport::Tdma }, ClusterSwap, _>(
            context, &rank,
        );
        let other = contramap::<
            VrfTensor<
                i32,
                Chips,
                stream::Cluster<V>,
                m![1 # 256],
                m![{ Groups<Rows> }, { Lanes<Rows> }],
            >,
            { Transport::Direct(Tu::Sub) },
            OfRows<Rows>,
            _,
        >(&mut *context, other.view());
        let rank = map(
            &mut *context,
            Map::<Global<Chips, i32, V, Rows>, OfRows<Rows>>::words(|x| x.max(&other)),
            rank.view(),
        );
        let token = map(
            &mut *context,
            Map::<Global<Chips, i32, V, Rows>, OfRows<Rows>>::words(|rank| {
                rank.rsub(V::SIZE as i32 - 1)
            }),
            rank.view(),
        );
        chosen::<V, Rows, _>(context, token)
    }
}

/// The ranks and maxima of each row's summaries, and the row's maximum.
type Tied<'a, Chips, V, Count, Slices, Rows> = (
    &'a Summaries<Chips, i32, V, Count, Slices, Rows>,
    &'a Summaries<Chips, f32, V, Count, Slices, Rows>,
    &'a Summary<Chips, f32, V, Slices, Rows>,
);

/// One slice's contiguous elements: a 256th of a spread vocabulary, its pointwise part of every
/// window when the windows fill fewer than 256 slices, otherwise its pointwise part of a window.
#[derive(Clone, Debug)]
pub struct Part<V>(PhantomData<V>);

impl<V: AxisName> AxisName for Part<V> {
    const NAME: Ident = Ident::new("Part");

    // A narrow vocabulary spreads when 256 slices of whole eight-element vectors hold it within the
    // index operand's 1024 elements per slice.
    const SIZE: usize =
        if Extent::<V>::NARROW && V::SIZE.is_multiple_of(256 * 8) && V::SIZE / 256 <= 1024 {
            V::SIZE / 256
        } else if Extent::<V>::NARROW {
            elementwise::Part::<m![V]>::SIZE * (V::SIZE / elementwise::Window::<m![V]>::SIZE)
        } else {
            elementwise::Part::<m![V]>::SIZE
        };
}

/// The elements of one transfer window, which every slice shares: the whole vocabulary unless its
/// pointwise windows fill all 256 slices.
#[derive(Clone, Debug)]
pub struct Extent<V>(PhantomData<V>);

impl<V: AxisName> Extent<V> {
    /// A vocabulary whose pointwise windows fill fewer than 256 slices: it transfers as one window,
    /// since the tensor DMA cannot factor a window index beside the padded slice axis.
    const NARROW: bool =
        elementwise::Window::<m![V]>::SIZE / elementwise::Part::<m![V]>::SIZE < 256;
}

impl<V: AxisName> AxisName for Extent<V> {
    const NAME: Ident = Ident::new("Window");

    const SIZE: usize = if Self::NARROW {
        V::SIZE
    } else {
        elementwise::Window::<m![V]>::SIZE
    };
}

/// Each row's token as the head returns it: one row moves into its padded slot, more rows already
/// sit in the cells the head returns.
fn chosen<V: AxisName, Rows: AxisName, Chips: M + 'static>(
    context: &mut Device,
    token: Global<Chips, i32, V, Rows>,
) -> Selected<Rows, Chips> {
    if const { Rows::SIZE == 1 } {
        // SAFETY: both clusters hold the same tokens after the symmetric swap.
        let token: DmTensor<
            i32,
            Chips,
            m![1 # 2],
            m![1 # 256],
            m![{ Groups<Rows> }, { Lanes<Rows> }],
        > = unsafe { token.reshape() };
        let mut output = Selected::<Rows, Chips>::new();
        contramap::<_, { Transport::Tdma }, (), _>(context, (token.view(), output.view_mut()));
        output
    } else {
        // SAFETY: both clusters hold the same tokens after the symmetric swap.
        unsafe { token.reshape() }
    }
}

/// Each row's largest rank among its `Count` summaries that tie its maximum, in every slice of
/// `Slices`.
fn tied_rank<V: AxisName, Count: M, Slices: M, Rows: AxisName, Chips: M + 'static>(
    context: &mut Device,
    (ranks, maxima, maximum): Tied<'_, Chips, V, Count, Slices, Rows>,
) -> Summary<Chips, i32, V, Slices, Rows> {
    let maximum = contramap::<
        VrfTensor<f32, Chips, stream::Cluster<V>, Slices, m![{ Groups<Rows> }, { Lanes<Rows> }]>,
        { Transport::Direct(Tu::Sub) },
        OfRows<Rows>,
        _,
    >(&mut *context, maximum.view());
    let shifted = map(
        &mut *context,
        Map::<
            Summaries<Chips, f32, V, Count, Slices, Rows>,
            Packets<m![{ Count }, { Groups<Rows> }], Lanes<Rows>>,
        >::on(|x| x.narrow().sub(&maximum).widen()),
        maxima.view(),
    );
    type Tile<Count, Rows> =
        m![{ Count }, 1 # ({ Batches<Rows> }), { Batch<Rows> }, { Lanes<Rows> }];
    type Place<Rows> = m![1 #{!} ({ Batches<Rows> }), { Batch<Rows> }, { Lanes<Rows> }];
    let mut rank: Summary<Chips, i32, V, Slices, Rows> = DmTensor::new();
    #[unroll]
    for batch in 0..<Batches<Rows> as M>::SIZE {
        let ranks = contramap::<
            VrfTensor<
                i32,
                Chips,
                stream::Cluster<V>,
                Slices,
                m![{ Batch<Rows> }, { Count }, { Lanes<Rows> }],
            >,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ Batch<Rows> }, { Count }], Lanes<Rows>>,
            _,
        >(
            &mut *context,
            ranks
                .view()
                .tile::<Batches<Rows>, 1, Tile<Count, Rows>>(batch),
        );
        reduce(
            &mut *context,
            Reduce::<
                { ReduceOp::Max },
                DmTensor<i32, Chips, stream::Cluster<V>, Slices, Place<Rows>>,
                OverSummaries<V, Count, Batch<Rows>, Rows>,
            >::on(
                |difference| difference.bits().add_sat(&ranks).narrow(),
                |rank| rank.widen(),
            ),
            (
                shifted
                    .view()
                    .tile::<Batches<Rows>, 1, Tile<Count, Rows>>(batch),
                rank.view_mut().tile::<Batches<Rows>, 1, Place<Rows>>(batch),
            ),
        );
    }
    rank
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Vocabulary = 262144];

    #[device(chip = 1)]
    fn argmax(
        device: &mut Device,
        selector: &Argmax<Vocabulary>,
        logits: &HbmTensor<bf16, Chip, m![Vocabulary]>,
    ) -> HbmTensor<i32, Chip, m![1 # 4]> {
        selector.forward(device, logits)
    }

    /// Finite BF16 maxima select the first index across signed-zero ties and window boundaries.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_first_finite_maximum() {
        let mut device = crate::tests::open(argmax.topology());
        let indices = HostTensor::<i32, m![Vocabulary]>::from_vec(
            (0..Vocabulary::SIZE).map(|i| (Vocabulary::SIZE - 1 - i) as i32),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let selector = Argmax::<Vocabulary>::new(indices);
        let cases: &[(&[(usize, f32)], usize)] = &[
            (&[(Vocabulary::SIZE - 1, 3.0)], Vocabulary::SIZE - 1),
            (&[(7, 2.0), (131_079, 2.0)], 7),
            (&[(1, -0.0), (Vocabulary::SIZE - 1, 0.0)], 1),
            (&[(1, 0.0), (Vocabulary::SIZE - 1, -0.0)], 1),
            (
                &[(0, bf16::from_bits(0x3f7f).to_f32()), (131_072, 1.0)],
                131_072,
            ),
            (&[(0, -0.5), (Vocabulary::SIZE - 1, -0.5)], 0),
            (&[(123, bf16::from_bits(0x7f7f).to_f32())], 123),
        ];
        for &(updates, expected) in cases {
            let mut values = vec![bf16::from_bits(0xff7f); Vocabulary::SIZE];
            for &(index, value) in updates {
                values[index] = bf16::from_f32(value);
            }
            let logits = HostTensor::<bf16, m![Vocabulary]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let selected = launch(argmax, (&mut device, &selector, &logits))
                .await
                .unwrap()
                .to_host::<m![1 # 4]>(&mut device.pdma)
                .await
                .unwrap();
            assert_eq!(
                selected.into_vec()[0],
                expected as i32,
                "updates: {updates:?}"
            );
        }
    }
}
