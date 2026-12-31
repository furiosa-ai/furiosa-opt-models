//! Rows gathered by byte offset or by position.

use crate::functional::embedding::{Embedding, embedding};
use crate::functional::normalization::{Blocked, Offset, Spread};
use crate::primitives::contramap::upload;
use crate::primitives::{Entry, Keyed, Lengths, Transport, contramap, flat_map};
use crate::tensor::cache::{Block, Blocks, Layer};
use crate::tensor::{
    Chip, dm, hbm, layout::RowGroups as Layout, live, live::Live, prelude::*, scalar::Index, view,
};
use std::io;
use std::marker::PhantomData;

/// Runtime list of individually retained contiguous rows.
pub type RowStorage<Width, D = f32, Chips = Chip> = Slice<HbmTensor<D, Chips, m![Width]>>;

type Selected<Chips, W, R, D> =
    DmTensor<D, Chips, m![1 # 2], m![{ Layout<R>::Lanes } # 256], m![W]>;
type Indices<Chips, R> = HbmTensor<i32, Chips, m![{ Layout<R>::Lanes }]>;
type Groups<R> = Layout<R>::Groups;
type Write<W, R> = Layout<R>::GroupMut<m![W]>;

/// The rows of a slice, the live rows `0..len` of an `R`-row envelope.
#[derive(DeviceSend)]
pub struct Rows<'a, D: Scalar, W: AxisName, R: AxisName, Chips: M + 'static = Chip> {
    source: &'a RowStorage<W, D, Chips>,
    /// The source's row count, which the device reads at the launch's start.
    count: Index<Chips>,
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
        let count = upload(device, &HostTensor::<i32, m![1]>::from_vec([rows]))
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
        let mut output: HbmTensor<D, Chips, m![R, W]> = hbm();
        for row in 0..live.rows() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    self.source[row].view(),
                    view::tile::<m![R], 1, m![R = 1 #{!} R, W], _>(output.view_mut(), row),
                ),
            );
        }
        (output, live)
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
    D: MaterializableScalar = bf16,
> {
    pub pool: Layer<&'a Blocks<Heads, Head, Block, D, Chips>>,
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

/// The rows of one span a head reads at once.
pub(crate) type Span = live::Rows<512>;

/// The rows of `input` at `offsets`, in the order of the offsets.
impl<W: AxisName, R: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Embedding<HbmTensor<D, Chips, m![R, W]>>
    for (&RowStorage<W, D, Chips>, &HbmTensor<i32, Chips, m![R]>)
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<D, Chips, m![R, W]> {
        let (input, offsets) = self;
        if const { <Groups<R> as M>::SIZE == 1 } {
            let selected = flat_map::<Selected<Chips, W, R, D>, (), _>(device, (input, offsets));
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &selected)
        } else {
            let mut output = hbm();
            for group in 0..<Groups<R> as M>::SIZE {
                let mut index: Indices<Chips, R> = hbm();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::tile::<
                            Groups<R>,
                            1,
                            m![{ Layout<R>::Selected }, { Layout<R>::Lanes }],
                            _,
                        >(offsets.view(), group),
                        index.view_mut(),
                    ),
                );
                let selected = flat_map::<Selected<Chips, W, R, D>, (), _>(device, (input, &index));
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        selected.view(),
                        view::tile::<Groups<R>, 1, Write<W, R>, _>(output.view_mut(), group),
                    ),
                );
            }
            output
        }
    }
}

/// Rows of a dense table, the table's rows any mapping before its features.
impl<W: AxisName, R: M, D: MaterializableScalar, C: AxisName, Chips: M + 'static>
    Embedding<HbmTensor<D, Chips, m![C, W]>>
    for (
        &HbmTensor<D, Chips, m![{ R }, W]>,
        &HbmTensor<i32, Chips, m![C]>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<D, Chips, m![C, W]> {
        let (input, offsets) = self;
        if const { <Groups<C> as M>::SIZE == 1 } {
            let selected =
                flat_map::<Selected<Chips, W, C, D>, Keyed<R, m![W]>, _>(device, (input, offsets));
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &selected)
        } else {
            let mut output = hbm();
            for group in 0..<Groups<C> as M>::SIZE {
                let mut index: Indices<Chips, C> = hbm();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::tile::<
                            Groups<C>,
                            1,
                            m![{ Layout<C>::Selected }, { Layout<C>::Lanes }],
                            _,
                        >(offsets.view(), group),
                        index.view_mut(),
                    ),
                );
                let selected = flat_map::<Selected<Chips, W, C, D>, Keyed<R, m![W]>, _>(
                    device,
                    (input, &index),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        selected.view(),
                        view::tile::<Groups<C>, 1, Write<W, C>, _>(output.view_mut(), group),
                    ),
                );
            }
            output
        }
    }
}

/// The blocks the read's indices name, laid out as its output.
impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Chips: M + 'static,
    D: MaterializableScalar,
> Embedding<DmTensor<D, Chips, C, S, E>> for Read<'_, Heads, Head, C, S, E, I, Chips, D>
{
    #[inline(always)]
    fn execute(self, context: &mut Device) -> DmTensor<D, Chips, C, S, E> {
        let Read { pool, indices, .. } = self;
        flat_map::<DmTensor<_, _, _, _, _>, (), _>(
            context,
            (
                // SAFETY: the host that fills the indices bounds them by the pool's blocks.
                unsafe { Entry::from_layer(pool) },
                indices,
            ),
        )
    }
}

/// As [`Read`], only up to each prefix length; what lies past it is unspecified.
impl<
    Heads: AxisName,
    Head: AxisName,
    C: M,
    S: M,
    E: M,
    I: M,
    Sparse: M,
    L: M,
    Chips: M + 'static,
    D: MaterializableScalar,
> Embedding<DmTensor<D, Chips, C, S, E>>
    for Prefix<Read<'_, Heads, Head, C, S, E, I, Chips, D>, Sparse, &HbmTensor<i32, Chips, L>>
{
    #[inline(always)]
    fn execute(self, context: &mut Device) -> DmTensor<D, Chips, C, S, E> {
        let Prefix {
            read: Read { pool, indices, .. },
            lengths,
            offset,
            ..
        } = self;
        flat_map::<DmTensor<_, _, _, _, _>, (), _>(
            context,
            (
                // SAFETY: the host that fills the indices bounds them by the pool's blocks.
                unsafe { Entry::from_layer(pool) },
                indices,
                Lengths::<Sparse, _, true>::new(lengths, offset),
            ),
        )
    }
}

/// As a [`Prefix`] of a read, the lengths read from scratchpad memory.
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
    D: MaterializableScalar,
> Embedding<DmTensor<D, Chips, C, S, E>>
    for Prefix<
        Read<'_, Heads, Head, C, S, E, I, Chips, D>,
        Sparse,
        &SpmTensor<i32, Chips, IdxC, IdxPe, L>,
    >
{
    #[inline(always)]
    fn execute(self, context: &mut Device) -> DmTensor<D, Chips, C, S, E> {
        let Prefix {
            read: Read { pool, indices, .. },
            lengths,
            offset,
            ..
        } = self;
        flat_map::<DmTensor<_, _, _, _, _>, (), _>(
            context,
            (
                // SAFETY: the host that fills the indices bounds them by the pool's blocks.
                unsafe { Entry::from_layer(pool) },
                indices,
                Lengths::<Sparse, _, true>::new(lengths, offset),
            ),
        )
    }
}

/// Tile `index` of `R` rows of the `rows` of `tile`, counted from its first row, among a launch's
/// `hidden` rows, each at its blocked byte offset, in the feature slices a head reads.
impl<Hidden: AxisName, Capacity: AxisName, R: AxisName> Embedding<Spread<Hidden, R>>
    for (
        &HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
        &HbmTensor<i32, Chip, m![Capacity]>,
        Live<(), Capacity>,
        usize,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Spread<Hidden, R> {
        let (hidden, rows, tile, index) = self;
        let mut offsets = hbm::<i32, Chip, m![R]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Capacity / R],
                    1,
                    m![Capacity / R = 1 # (Capacity / R), Capacity % R],
                    _,
                >(rows.view(), tile.start() / R::SIZE + index),
                offsets.view_mut(),
            ),
        );
        flat_map::<Spread<Hidden, R>, Keyed<m![Capacity], m![Hidden]>, _>(
            device,
            (hidden, &offsets),
        )
    }
}

/// The span `tile` of the same rows, gathered a wave of 128 at a time.
impl<Hidden: AxisName, Capacity: AxisName> Embedding<Spread<Hidden, Span>>
    for (
        &HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
        &HbmTensor<i32, Chip, m![Capacity]>,
        Live<(), Capacity>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Spread<Hidden, Span> {
        let (hidden, rows, tile) = self;
        type Wave = live::Rows<128>;
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        let mut span: Spread<Hidden, Span> = dm();
        let (_, waves) = tile.groups::<Wave>();
        for wave in 0..waves {
            let gathered: Spread<Hidden, Wave> =
                embedding(&mut *device, (hidden, rows, tile, wave));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    gathered.view(),
                    view::tile::<
                        m![Span / Wave],
                        1,
                        m![ Span / Wave = 1 #{!} (Span / Wave), Span % Wave, { Offset<Hidden> } ],
                        _,
                    >(span.view_mut(), wave),
                ),
            );
        }
        span
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::attention::geometry::Hidden;
    use crate::modules::indexing::Gather;
    use crate::tensor::layout::{Eight, Single, Sixteen};
    use furiosa_opt_std::prelude::HbmBuffer;
    use furiosa_opt_std::prelude::HostBufferSlice;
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
                let bytes = row * Width::SIZE * D::BITS / 8..(row + 1) * Width::SIZE * D::BITS / 8;
                source.alias(bytes).unwrap().try_into().unwrap()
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
        let mut output: HbmTensor<D, m![1], m![Rows, Width]> =
            buffer.alias(..).unwrap().try_into().unwrap();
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
