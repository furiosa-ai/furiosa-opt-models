//! Rows gathered by byte offset or by position.

use crate::Module;
use crate::ops::describe::{Describe, MethodSpec, OpDesc, Param};
use crate::ops::index::table::{self, Access, Offsets};
use crate::ops::method::{Target, Tdma};
use crate::tensor::cache::Blocks;
use crate::tensor::cache::{Block, KeyValue, Layer};
use crate::tensor::describe::TensorDesc;
use crate::tensor::map::SizeOf;
use crate::tensor::{
    axis::Tile, live::Live, mapping::Rows as Layout, parallel::Chip, scalar::Value,
};
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData};

/// Runtime list of individually retained contiguous rows.
pub type RowStorage<Width, D = f32, Chips = Chip> = Slice<HbmTensor<D, Chips, m![Width]>>;

/// Rows selected by index: rows of a row list, a dense tensor or key and value storage at aligned
/// byte offsets, one lane group of at most eight rows a transfer, and the rows of a paged history.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Gather;

type Selected<Chips, W, R, D> =
    DmTensor<D, Chips, m![1 # 2], m![{ Layout<R>::Lanes } # 256], m![W]>;
type Indices<Chips, R> = HbmTensor<i32, Chips, m![{ Layout<R>::Lanes }]>;
type Groups<R> = Layout<R>::Groups;
type Write<W, R> = Layout<R>::GroupMut<m![W]>;

impl<W: AxisName, R: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(&RowStorage<W, D, Chips>, &HbmTensor<i32, Chips, m![R]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (&RowStorage<W, D, Chips>, &HbmTensor<i32, Chips, m![R]>),
    ) -> Self::Output {
        if const { <Groups<R> as M>::SIZE == 1 } {
            let selected: Selected<Chips, W, R, D> = input
                .gather::<m![1], m![W]>()
                .by_byte_offsets(offsets)
                .to_dm(&mut device.tdma);
            selected.to_hbm(&mut device.tdma)
        } else {
            let mut output = HbmTensor::new();
            for group in 0..<Groups<R> as M>::SIZE {
                let mut index: Indices<Chips, R> = HbmTensor::new();
                offsets
                    .view()
                    .tile::<Groups<R>, 1, m![{ Layout<R>::Selected }, { Layout<R>::Lanes }]>(group)
                    .to_hbm_view(&mut device.tdma, index.view_mut());
                let selected: Selected<Chips, W, R, D> = input
                    .gather::<m![1], m![W]>()
                    .by_byte_offsets(&index)
                    .to_dm(&mut device.tdma);
                selected.view().to_hbm_view(
                    &mut device.tdma,
                    output.view_mut().tile::<Groups<R>, 1, Write<W, R>>(group),
                );
            }
            output
        }
    }
}

impl<W: AxisName, R: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&(RowStorage<W, D, Chips>, HbmTensor<i32, Chips, m![R]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): &(RowStorage<W, D, Chips>, HbmTensor<i32, Chips, m![R]>),
    ) -> Self::Output {
        self.forward(device, (input, offsets))
    }
}

/// Rows of a dense table, the table's rows any mapping before its features.
impl<W: AxisName, R: M, D: MaterializableScalar, C: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![{ R }, W]>,
        &HbmTensor<i32, Chips, m![C]>,
    )> for Gather
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (
            &HbmTensor<D, Chips, m![{ R }, W]>,
            &HbmTensor<i32, Chips, m![C]>,
        ),
    ) -> Self::Output {
        if const { <Groups<C> as M>::SIZE == 1 } {
            let selected: Selected<Chips, W, C, D> = input
                .gather::<R, m![W]>()
                .by_byte_offsets(offsets)
                .to_dm(&mut device.tdma);
            selected.to_hbm(&mut device.tdma)
        } else {
            let mut output = HbmTensor::new();
            for group in 0..<Groups<C> as M>::SIZE {
                let mut index: Indices<Chips, C> = HbmTensor::new();
                offsets
                    .view()
                    .tile::<Groups<C>, 1, m![{ Layout<C>::Selected }, { Layout<C>::Lanes }]>(group)
                    .to_hbm_view(&mut device.tdma, index.view_mut());
                let selected: Selected<Chips, W, C, D> = input
                    .gather::<R, m![W]>()
                    .by_byte_offsets(&index)
                    .to_dm(&mut device.tdma);
                selected.view().to_hbm_view(
                    &mut device.tdma,
                    output.view_mut().tile::<Groups<C>, 1, Write<W, C>>(group),
                );
            }
            output
        }
    }
}

impl<W: AxisName, N: AxisName, C: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&(HbmTensor<D, Chips, m![N, W]>, HbmTensor<i32, Chips, m![C]>)> for Gather
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, offsets): &(HbmTensor<D, Chips, m![N, W]>, HbmTensor<i32, Chips, m![C]>),
    ) -> Self::Output {
        self.forward(device, (rows, offsets))
    }
}

/// The rows of a slice, the live rows `0..len` of an `R`-row envelope.
#[derive(DeviceSend)]
pub struct Rows<'a, D: Scalar, W: AxisName, R: AxisName, Chips: M + 'static = Chip> {
    source: &'a RowStorage<W, D, Chips>,
    /// The source's row count, which the device reads at the launch's start.
    count: Value<Chips>,
    shape: PhantomData<R>,
}

impl<'a, D: Scalar, W: AxisName, R: AxisName, Chips: M + 'static> Rows<'a, D, W, R, Chips> {
    /// Borrow `source` and upload its row count; refuse more rows than the envelope holds.
    pub async fn new(device: &mut Device, source: &'a RowStorage<W, D, Chips>) -> io::Result<Self> {
        if source.len() > R::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rows exceed the compiled envelope",
            ));
        }
        let rows = i32::try_from(source.len()).expect("an envelope's rows fit I32");
        let count = HostTensor::<i32, m![1]>::from_vec([rows])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(Self {
            source,
            count,
            shape: PhantomData,
        })
    }

    /// The rows the source holds, read by the device from the uploaded count.
    pub(crate) fn live(&self) -> Live<(), R> {
        Live::<(), R>::read(&self.count)
    }

    pub(crate) fn source(&self) -> &'a RowStorage<W, D, Chips> {
        self.source
    }
}

impl<D: MaterializableScalar, W: AxisName, R: AxisName, Chips: M + 'static>
    Rows<'_, D, W, R, Chips>
{
    /// The live rows staged as the first rows of an envelope tensor, whose later rows are
    /// unspecified.
    pub(crate) fn stage(
        &self,
        device: &mut Device,
    ) -> (HbmTensor<D, Chips, m![R, W]>, Live<(), R>) {
        let live = self.live();
        let mut output: HbmTensor<D, Chips, m![R, W]> = HbmTensor::new();
        for row in 0..live.rows() {
            self.source[row].view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<m![R], 1, m![R = 1 #{!} R, W]>(row),
            );
        }
        (output, live)
    }
}

/// Copy a slice's rows into the first rows of a compiled envelope; later rows are unspecified.
#[derive(DeviceSend)]
pub struct Copy<Width, Rows, D = bf16>(PhantomData<(Width, Rows, D)>);

impl<Width, Rows, D> Default for Copy<Width, Rows, D> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Width: AxisName, Rows: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&RowStorage<Width, D, Chips>> for Copy<Width, Rows, D>
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(&self, device: &mut Device, source: &RowStorage<Width, D, Chips>) -> Self::Output {
        let mut output: HbmTensor<D, Chips, m![Rows, Width]> = HbmTensor::new();
        #[unroll]
        for row in 0..Rows::SIZE {
            if row < source.len() {
                source[row].view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Width]>(row),
                );
            }
        }
        output
    }
}

impl<Width: AxisName, Rows: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&mut &RowStorage<Width, D, Chips>> for Copy<Width, Rows, D>
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        source: &mut &RowStorage<Width, D, Chips>,
    ) -> Self::Output {
        self.forward(device, *source)
    }
}

/// Tile `at` of a slice's `live` rows, `N` rows a tile, into the rows of one tile; rows past the
/// live ones are unspecified.
impl<Width: AxisName, R: AxisName, D: MaterializableScalar, const N: usize, Chips: M + 'static>
    Module<((&RowStorage<Width, D, Chips>, Live<(), R>), usize)> for Copy<Width, Tile<R, N>, D>
{
    type Output = HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        ((source, live), at): ((&RowStorage<Width, D, Chips>, Live<(), R>), usize),
    ) -> Self::Output {
        type T<R, const N: usize> = Symbol<Tile<R, N>>;
        let mut rows: HbmTensor<D, Chips, m![{ T<R, N> }, Width]> = HbmTensor::new();
        #[unroll]
        for lane in 0..<T<R, N> as M>::SIZE {
            let row = at * <T<R, N> as M>::SIZE + lane;
            if row < live.rows() {
                source[row].view().to_hbm_view(
                    &mut device.tdma,
                    rows.view_mut().tile::<T<R, N>, 1, m![
                        { T<R, N> } = 1 #{!} ({ T<R, N> }), Width
                    ]>(lane),
                );
            }
        }
        rows
    }
}

/// Key and value rows from caller-owned storage at independent byte offsets.
impl<Width: AxisName, Count: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &table::KeyValue<RowStorage<Width, D, Chips>>,
        &Offsets<Count, Chips>,
    )> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Count, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        (cache, offsets): (
            &table::KeyValue<RowStorage<Width, D, Chips>>,
            &Offsets<Count, Chips>,
        ),
    ) -> Self::Output {
        (
            self.forward(&mut *device, (&cache.0, &offsets.0)),
            self.forward(device, (&cache.1, &offsets.1)),
        )
    }
}

impl<Width: AxisName, Count: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<&Access<Width, Count, D, Chips>> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Count, Width]>>;

    fn forward(&self, device: &mut Device, cache: &Access<Width, Count, D, Chips>) -> Self::Output {
        self.forward(device, (&cache.0, &cache.1.0))
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(&RowStorage<W, D, Chips>, &Offsets<Q, Chips>)> for Gather
{
    type Output = table::KeyValue<HbmTensor<D, Chips, m![Q, W]>>;

    fn forward(
        &self,
        device: &mut Device,
        (storage, offsets): (&RowStorage<W, D, Chips>, &Offsets<Q, Chips>),
    ) -> Self::Output {
        (
            self.forward(&mut *device, (storage, &offsets.0)),
            self.forward(device, (storage, &offsets.1)),
        )
    }
}

pub struct Read<
    'a,
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Chips: M + 'static = Chip,
> {
    pub pool: Layer<&'a Blocks<Heads, Head, bf16, Chips>>,
    pub indices: &'a HbmTensor<i32, Chips, I>,
    pub output: PhantomData<(C, S, E)>,
}

/// `read` limited to each batch's first `lengths` sparse positions past `offset`; a batch may read
/// up to the longest prefix, so its cells past its own are unspecified.
pub struct Prefix<Read, Sparse: M, Lengths> {
    pub read: Read,
    pub lengths: Lengths,
    pub offset: i32,
    pub sparse: PhantomData<Sparse>,
}

/// `read` limited to each batch's first `lengths` sparse positions past `offset`; destination
/// cells past the transferred prefix are zero-initialized.
pub struct PrefixZeroed<Read, Sparse: M, Lengths> {
    pub read: Read,
    pub lengths: Lengths,
    pub offset: i32,
    pub sparse: PhantomData<Sparse>,
}

impl<Heads: AxisName, Head: AxisName, C: M, S: M, E: M, I: M, Chips: M + 'static>
    Module<Read<'_, Heads, Head, C, S, E, I, Chips>> for Gather
{
    type Output = DmTensor<bf16, Chips, C, S, E>;

    fn forward(
        &self,
        context: &mut Device,
        Read { pool, indices, .. }: Read<'_, Heads, Head, C, S, E, I, Chips>,
    ) -> Self::Output {
        // SAFETY: the caller supplies offsets in range of this layer's blocks.
        unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(indices)
                .entry(pool.entry)
                .unchecked()
                .to_dm(&mut context.tdma)
        }
    }
}

impl<Heads: AxisName, Head: AxisName, C: M, S: M, E: M, I: M, Sparse: M, L: M, Chips: M + 'static>
    Module<Prefix<Read<'_, Heads, Head, C, S, E, I, Chips>, Sparse, &HbmTensor<i32, Chips, L>>>
    for Gather
{
    type Output = DmTensor<bf16, Chips, C, S, E>;

    fn forward(
        &self,
        context: &mut Device,
        Prefix {
            read: Read { pool, indices, .. },
            lengths,
            offset,
            ..
        }: Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips>,
            Sparse,
            &HbmTensor<i32, Chips, L>,
        >,
    ) -> Self::Output {
        // SAFETY: the caller bounds every index up to the longest prefix by this layer's blocks.
        unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(indices)
                .prefix::<Sparse, _>(lengths, offset)
                .overfetch()
                .entry(pool.entry)
                .unchecked()
                .to_dm(&mut context.tdma)
        }
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Sparse: M,
    IdxC: M,
    IdxPe: M,
    L: M,
    Chips: M + 'static,
>
    Module<
        Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips>,
            Sparse,
            &SpmTensor<i32, Chips, IdxC, IdxPe, L>,
        >,
    > for Gather
{
    type Output = DmTensor<bf16, Chips, C, S, E>;

    fn forward(
        &self,
        context: &mut Device,
        Prefix {
            read: Read { pool, indices, .. },
            lengths,
            offset,
            ..
        }: Prefix<
            Read<'_, Heads, Head, C, S, E, I, Chips>,
            Sparse,
            &SpmTensor<i32, Chips, IdxC, IdxPe, L>,
        >,
    ) -> Self::Output {
        // SAFETY: the caller bounds every index up to the longest prefix by this layer's blocks.
        unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(indices)
                .prefix_spm::<Sparse, _, _, _>(lengths, offset)
                .overfetch()
                .entry(pool.entry)
                .unchecked()
                .to_dm(&mut context.tdma)
        }
    }
}

impl<Heads: AxisName, Head: AxisName, C: M, S: M, E: M, I: M, Sparse: M, L: M, Chips: M + 'static>
    Module<
        PrefixZeroed<Read<'_, Heads, Head, C, S, E, I, Chips>, Sparse, &HbmTensor<i32, Chips, L>>,
    > for Gather
{
    type Output = DmTensor<bf16, Chips, C, S, E>;

    fn forward(
        &self,
        context: &mut Device,
        PrefixZeroed {
            read: Read { pool, indices, .. },
            lengths,
            offset,
            ..
        }: PrefixZeroed<
            Read<'_, Heads, Head, C, S, E, I, Chips>,
            Sparse,
            &HbmTensor<i32, Chips, L>,
        >,
    ) -> Self::Output {
        let mut output: DmTensor<bf16, Chips, C, S, E> = DmTensor::new();
        output
            .view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut context.sub);
        // SAFETY: the caller bounds every index up to the longest prefix by this layer's blocks.
        unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(indices)
                .prefix::<Sparse, _>(lengths, offset)
                .overfetch()
                .entry(pool.entry)
                .unchecked()
                .to_dm_view(&mut context.tdma, output.view_mut());
        }
        output
    }
}

/// Derives the gather/scatter domain from an SPM index's `(cluster, pe, element)` placement.
pub trait PosDomain<Elem: M>: M {
    type Domain: M;
}

impl<const N: usize, Elem: M> PosDomain<Elem> for Broadcast<N> {
    type Domain = Elem;
}

impl<A: AxisName, Elem: M> PosDomain<Elem> for Symbol<A> {
    type Domain = Pair<Symbol<A>, Elem>;
}

impl<L: M, R: M, Elem: M> PosDomain<Elem> for Pair<L, R> {
    type Domain = Pair<Pair<L, R>, Elem>;
}

impl<L: PosDomain<Elem>, F: Count + 'static, const KIND: PaddingKind, Elem: M> PosDomain<Elem>
    for Padding<L, F, KIND>
{
    type Domain = L::Domain;
}

impl<'a, 'b, D, X, N, Payload, IdxX, L, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b HbmTensor<i32, IdxX, L>,
        usize,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets, prefix): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b HbmTensor<i32, IdxX, L>,
            usize,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, IdxX, L, false>() };
        check_dm::<C, S>();
        assert!(
            prefix <= L::SIZE,
            "Gather sparse prefix {prefix} exceeds index domain {}",
            L::SIZE
        );
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(offsets)
            .sparse_prefix(prefix as i32)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, D, X, N, Payload, IdxX, L, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b HbmTensor<i32, IdxX, L>,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b HbmTensor<i32, IdxX, L>,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, IdxX, L, false>() };
        check_dm::<C, S>();
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(offsets)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, 'c, D, X, N, Payload, IdxX, L, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b HbmTensor<i32, IdxX, L>,
        &'c HbmTensor<i32, X, m![1]>,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets, lengths): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b HbmTensor<i32, IdxX, L>,
            &'c HbmTensor<i32, X, m![1]>,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, IdxX, L, false>() };
        check_dm::<C, S>();
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(offsets)
            .prefix::<L, m![1]>(lengths, 0)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, D, X, N, Payload, IdxX, IdxC, IdxPe, IdxE, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    IdxPe: PosDomain<IdxE>,
    IdxC: PosDomain<IdxPe::Domain>,
    IdxE: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, positions): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, IdxX, IdxC::Domain, false>() };
        check_dm::<C, S>();
        table
            .gather::<N, Payload>()
            .by_positions::<IdxC::Domain>(positions)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, 'c, D, X, N, Payload, IdxC, IdxPe, IdxE, Batch, Sparse, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
        &'c HbmTensor<i32, X, Batch>,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxPe: PosDomain<IdxE>,
    IdxC: PosDomain<IdxPe::Domain, Domain = Pair<Batch, Sparse>>,
    IdxE: M,
    Batch: M,
    Sparse: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, positions, lengths): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
            &'c HbmTensor<i32, X, Batch>,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, X, Pair<Batch, Sparse>, false>() };
        check_dm::<C, S>();
        table
            .gather::<N, Payload>()
            .by_positions::<Pair<Batch, Sparse>>(positions)
            .prefix::<Sparse, _>(lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, 'c, D, X, N, Payload, IdxC, IdxPe, IdxE, Outer, Batch, Sparse, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
        &'c HbmTensor<i32, X, Pair<Outer, Batch>>,
        usize,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxPe: PosDomain<IdxE>,
    IdxC: PosDomain<IdxPe::Domain, Domain = Pair<Batch, Sparse>>,
    IdxE: M,
    Outer: M + 'static,
    Batch: M,
    Sparse: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, positions, lengths, index): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
            &'c HbmTensor<i32, X, Pair<Outer, Batch>>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE > 0,
                "Gather length bank outer axis must be non-zero"
            );
            check_indexed::<D, X, N, Payload, X, Pair<Batch, Sparse>, false>();
        };
        check_dm::<C, S>();
        // SAFETY: aliasing a read-only tile view preserves lifetime within this call.
        let row_lengths: HbmTensor<i32, X, Batch> = unsafe {
            lengths
                .view()
                .tile::<Outer, 1, m![{ Outer } = 1 # ({ Symbol<SizeOf<Outer>> }), { Batch }]>(
                    index % Outer::SIZE,
                )
                .alias()
        };
        table
            .gather::<N, Payload>()
            .by_positions::<Pair<Batch, Sparse>>(positions)
            .prefix::<Sparse, _>(&row_lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma)
    }
}

impl<A> Describe<A> for Gather {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Gather",
            params: Vec::new(),
            method: MethodSpec::Tdma,
        }
    }
}

impl<Dst: TensorDesc, A> Describe<A> for Target<Gather, Dst, Tdma> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Gather",
            params: vec![Param::Tensor {
                tensor: Dst::describe(),
            }],
            method: MethodSpec::Tdma,
        }
    }
}

pub(super) fn check_dm<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= 256,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}

pub(super) const fn check_indexed<D, X: M, N: M, Payload: M, IdxX: M, L: M, const SCATTER: bool>() {
    assert!(N::SIZE > 0 && Payload::SIZE > 0 && L::SIZE > 0);
    assert!(
        IdxX::SIZE == X::SIZE,
        "indexed transfer index chip count must match table chips"
    );
    assert!(
        !SCATTER || L::SIZE <= N::SIZE,
        "Scatter live width exceeds destination slot capacity"
    );
    let stride = Payload::SIZE * core::mem::size_of::<D>();
    assert!(
        stride > 0 && stride.is_multiple_of(4),
        "indexed payload stride must be 4-byte aligned"
    );
    assert!(
        matches!(N::SIZE.checked_mul(stride), Some(bytes) if bytes <= i32::MAX as usize),
        "indexed table byte extent exceeds signed 32-bit offset range"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::geometry::Hidden;
    use crate::tensor::axis::{Eight, Single, Sixteen};
    use crate::tensor::memory::alias;
    use furiosa_opt_std::runtime::launch;

    #[device(chip = 1)]
    fn selected<Width: AxisName, D: MaterializableScalar, Rows: AxisName>(
        device: &mut Device,
        select: &Gather,
        input: &(RowStorage<Width, D>, HbmTensor<i32, m![1], m![Rows]>),
    ) -> HbmTensor<D, m![1], m![Rows, Width]> {
        select.forward(device, input)
    }

    async fn select<D: MaterializableScalar, Width: AxisName, Rows: AxisName>(
        values: Vec<D>,
        rows: Vec<usize>,
    ) {
        assert_eq!(rows.len(), Rows::SIZE);
        let mut device = crate::tests::open(selected.topology());
        let mut bytes = vec![0; D::size_in_bytes_from_length(values.len())];
        for (index, &value) in values.iter().enumerate() {
            D::store(&mut bytes, index, value);
        }
        let source = HostBufferSlice::from(&bytes)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let source: RowStorage<Width, D> = (0..values.len() / Width::SIZE)
            .map(|row| {
                alias(
                    &source,
                    row * Width::SIZE * D::BITS / 8..(row + 1) * Width::SIZE * D::BITS / 8,
                )
                .unwrap()
            })
            .collect();
        let bytes = rows
            .iter()
            .map(|&row| i32::try_from(row * Width::SIZE * D::BITS / 8).unwrap())
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let indices = HostBufferSlice::from(&bytes)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let offsets: HbmTensor<i32, m![1], m![Rows]> = indices.try_into().unwrap();
        let buffer = HbmBuffer::alloc(&device, Rows::SIZE * Width::SIZE * D::BITS / 8).unwrap();
        let mut output: HbmTensor<D, m![1], m![Rows, Width]> = alias(&buffer, ..).unwrap();
        let model = Gather;
        let input = (source, offsets);
        launch(selected, (&mut device, &model, &input))
            .output(&mut output)
            .await
            .unwrap();
        let actual = buffer.to_host(&mut device.pdma).await.unwrap();
        for (index, row) in rows.into_iter().enumerate() {
            for column in 0..Width::SIZE {
                assert_eq!(
                    D::load(&actual, index * Width::SIZE + column),
                    values[row * Width::SIZE + column],
                    "row {index}, column {column}",
                );
            }
        }
    }

    #[device(chip = 1)]
    fn gathered<Width: AxisName, D: MaterializableScalar, Source: AxisName, Rows: AxisName>(
        device: &mut Device,
        select: &Gather,
        input: &(
            HbmTensor<D, m![1], m![Source, Width]>,
            HbmTensor<i32, m![1], m![Rows]>,
        ),
    ) -> HbmTensor<D, m![1], m![Rows, Width]> {
        select.forward(device, input)
    }

    axes![Source = 5, Many = 512];

    async fn gather<D: MaterializableScalar, Width: AxisName, Rows: AxisName>(
        values: Vec<D>,
        rows: Vec<usize>,
    ) {
        assert_eq!(rows.len(), Rows::SIZE);
        let mut device = crate::tests::open(gathered.topology());
        let source = HostTensor::<D, m![Source, Width]>::from_vec(values.clone())
            .to_hbm::<m![1], m![Source, Width]>(&mut device.pdma)
            .await
            .unwrap();
        let offsets = HostTensor::<i32, m![Rows]>::from_vec(
            rows.iter()
                .map(|&row| i32::try_from(row * Width::SIZE * D::BITS / 8).unwrap()),
        )
        .to_hbm::<m![1], m![Rows]>(&mut device.pdma)
        .await
        .unwrap();
        let model = Gather;
        let actual = launch(gathered, (&mut device, &model, &(source, offsets)))
            .await
            .unwrap()
            .to_host::<m![Rows, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, row) in rows.into_iter().enumerate() {
            for column in 0..Width::SIZE {
                assert_eq!(
                    actual[index * Width::SIZE + column],
                    values[row * Width::SIZE + column],
                    "row {index}, column {column}",
                );
            }
        }
    }

    /// Byte offsets select complete rows of a dense tensor in one, two or sixty-four gather groups.
    #[tokio::test]
    async fn selects_requested_rows_of_a_tensor() {
        let values = |width: usize| {
            (0..Source::SIZE * width).map(move |index| {
                (((index / width) * 37 + (index % width) * 13) % 251) as f32 - 125.0
            })
        };
        gather::<f32, Hidden<512>, Single>(values(512).collect(), vec![3]).await;
        gather::<f32, Hidden<1024>, Sixteen>(
            values(1024).collect(),
            (0..16).map(|row| (row * 3) % 5).collect(),
        )
        .await;
        gather::<f32, Hidden<512>, Many>(
            values(512).collect(),
            (0..Many::SIZE).map(|row| (row * 3) % 5).collect(),
        )
        .await;
    }

    /// Byte offsets select complete rows for both dtypes and single or multiple gather groups.
    #[tokio::test]
    async fn selects_requested_rows() {
        let values = |width| {
            (0..5 * width).map(move |index| {
                (((index / width) * 37 + (index % width) * 13) % 251) as f32 - 125.0
            })
        };
        select::<f32, Hidden<512>, Single>(values(512).collect(), vec![2]).await;
        select::<bf16, Hidden<768>, Eight>(
            values(768).map(bf16::from_f32).collect(),
            vec![2, 0, 2, 4, 1, 3, 0, 4],
        )
        .await;
        select::<f32, Hidden<1024>, Sixteen>(
            values(1024).collect(),
            (0..16).map(|row| (row * 3) % 5).collect(),
        )
        .await;
    }
}
