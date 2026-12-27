use furiosa_opt_std::prelude::*;

use core::marker::PhantomData;

use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::{Direct, Sub, Tdma};

use crate::tensor::map::SizeOf;
use crate::tensor::mapping::Packet;

/// One place of the axes `A` and `B` of `[L, A, N, B, R]`.
type Place<L, A, N, B, R> = m![
    { L },
    { A } = 1 # ({ Symbol<SizeOf<A>> }),
    { N },
    { B } = 1 # ({ Symbol<SizeOf<B>> }),
    { R }
];
type PlaceMut<L, A, N, B, R> = m![
    { L },
    { A } = 1 #{!} ({ Symbol<SizeOf<A>> }),
    { N },
    { B } = 1 #{!} ({ Symbol<SizeOf<B>> }),
    { R }
];

/// The first `.0` positions of `Row`, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<Row>(pub usize, PhantomData<fn() -> Row>);

impl<Row> Prefix<Row> {
    pub const fn new(count: usize) -> Self {
        Self(count, PhantomData)
    }
}

/// Loads the part of an HBM tensor that a view selects.
impl<'a, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M>
    Module<HbmTensorView<'a, D, X, Source>> for Contramap<DmTensor<D, X, C, S, E>, Tdma>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: HbmTensorView<'a, D, X, Source>,
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        source.to_dm(&mut device.tdma)
    }
}

/// Loads the first rows into a tensor whose other rows keep their values.
impl<'a, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M, Row: M>
    Module<(
        HbmTensorView<'a, D, X, Source>,
        Prefix<Row>,
        DmTensorViewMut<'a, D, X, C, S, E>,
    )> for Contramap<DmTensor<D, X, C, S, E>, Tdma>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, count, into): (
            HbmTensorView<'a, D, X, Source>,
            Prefix<Row>,
            DmTensorViewMut<'a, D, X, C, S, E>,
        ),
    ) {
        check_dm_bounds::<C, S>();
        source.to_dm_prefix::<Row, _, _, _, _>(&mut device.tdma, into, count.0);
    }
}

/// Stores the first rows into a tensor whose other rows keep their values.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M, Row: M>
    Module<(
        DmTensorView<'a, D, X, C, S, Source>,
        Prefix<Row>,
        HbmTensorViewMut<'a, D, X, E>,
    )> for Contramap<HbmTensor<D, X, E>, Tdma>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, count, into): (
            DmTensorView<'a, D, X, C, S, Source>,
            Prefix<Row>,
            HbmTensorViewMut<'a, D, X, E>,
        ),
    ) {
        source.to_hbm_prefix::<Row, _, _, _>(&mut device.tdma, into, count.0);
    }
}

/// Reorders the values of every slice, read in the order they are written.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, Direct<Sub>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit()
    }
}

/// Fills registers from the part of a tensor that a view selects.
impl<'a, D, V, X: M, C: M, S: M, Source: M, E: M> Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<VrfTensor<V, X, C, S, E>, Direct<Sub>>
where
    D: MaterializableScalar + FetchCast<V>,
    V: VeScalar,
{
    type Output = VrfTensor<V, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<V>> })], m![{ E } % ({ Symbol<Packet<V>> })]>()
            .fetch_cast::<V>()
            .collect::<m![{ E } / ({ Symbol<Packet<V>> })], m![{ E } % ({ Symbol<Packet<V>> })]>()
            .to_vrf()
    }
}

/// Fills contraction registers, `Lane` by `Lane`, from the part of a tensor that a view selects.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Lane: M, E: M>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, E>, Direct<Sub>>
{
    type Output = TrfTensor<D, X, C, S, Lane, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .to_trf()
    }
}

/// Turns columns into rows: a packet across `Column` leaves as one value of each of its rows.
impl<'a, 'b, X: M, C: M, S: M, Source: M, Column, Pad, Row, const KIND: PaddingKind>
    Module<(
        DmTensorView<'a, bf16, X, C, S, Source>,
        DmTensorViewMut<'b, bf16, X, C, S, Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>>,
    )>
    for Contramap<
        DmTensor<bf16, X, C, S, Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>>,
        Direct<Sub>,
    >
where
    Column: AxisName,
    Pad: Count + 'static,
    Row: AxisName,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, into): (
            DmTensorView<'a, bf16, X, C, S, Source>,
            DmTensorViewMut<
                'b,
                bf16,
                X,
                C,
                S,
                Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>,
            >,
        ),
    ) {
        const {
            assert!(
                Column::SIZE.is_multiple_of(16) && Row::SIZE.is_multiple_of(4),
                "a turn moves 16 columns by 4 rows at a time"
            );
        }
        device
            .sub
            .begin(source)
            .fetch::<m![Column / 16, Row], m![Column % 16]>()
            .collect::<m![Column / 16, Row], m![Column % 16]>()
            .transpose::<m![Column / 16, Row / 4, Column % 16], m![Row % 4 # 16]>()
            .commit_trim::<m![Row % 4]>()
            .commit_view(into);
    }
}

/// The part of `source`, `[L, A, N, B, R]` in any grouping of its axes, at place `a` of axis `A`
/// and place `b` of axis `B`.
pub fn at<
    'a,
    L: M,
    A: M + 'static,
    N: M,
    B: M + 'static,
    R: M,
    D: MaterializableScalar,
    X: M,
    Source: M,
>(
    source: HbmTensorView<'a, D, X, Source>,
    (a, b): (usize, usize),
) -> HbmTensorView<'a, D, X, Place<L, A, N, B, R>> {
    source
        .tile::<A, 1, m![{ L }, { A } = 1 # ({ Symbol<SizeOf<A>> }), { N }, { B }, { R }]>(a)
        .tile::<B, 1, Place<L, A, N, B, R>>(b)
}

/// As [`at`], to write.
pub fn at_mut<
    'a,
    L: M,
    A: M + 'static,
    N: M,
    B: M + 'static,
    R: M,
    D: MaterializableScalar,
    X: M,
    Into: M,
>(
    into: HbmTensorViewMut<'a, D, X, Into>,
    (a, b): (usize, usize),
) -> HbmTensorViewMut<'a, D, X, PlaceMut<L, A, N, B, R>> {
    into.tile::<A, 1, m![{ L }, { A } = 1 #{!} ({ Symbol<SizeOf<A>> }), { N }, { B }, { R }]>(a)
        .tile::<B, 1, PlaceMut<L, A, N, B, R>>(b)
}

#[cfg(test)]
mod tests {
    use super::Contramap;
    use crate::Module;
    use crate::ops::{
        functional::normalization::tests::random,
        primitives::method::{Direct, Sub},
    };
    use crate::tests::DEVICE;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Lane = 128, Padded = 136, Key = 80];
    type Squares = m![Key / 8, Lane / 8, Key % 8, Lane % 8];
    type Columns =
        Pair<Padding<Symbol<Lane>, Symbol<Padded>, { PaddingKind::Bottom }>, Symbol<Key>>;
    type Turned = DmTensor<bf16, m![1], m![1 # 2], m![1 # 256], Columns>;

    #[device(chip = 1)]
    fn turn(
        device: &mut Device,
        squares: &HbmTensor<bf16, m![1], Squares>,
    ) -> HbmTensor<bf16, m![1], Columns> {
        let squares: DmTensor<bf16, m![1], m![1 # 2], m![1 # 256], Squares> =
            squares.to_dm(&mut device.tdma);
        let mut turned = Turned::new();
        Contramap::<Turned, Direct<Sub>>::new()
            .forward(&mut *device, (squares.view(), turned.view_mut()));
        turned.to_hbm(&mut device.tdma)
    }

    /// Rows stored in eight-by-eight squares come out as whole columns.
    #[tokio::test(flavor = "current_thread")]
    async fn turns_squares_into_columns() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(turn.topology());
        let rows = random(80 * 128, 7);
        let squares = HostTensor::<bf16, m![Key, Lane]>::from_vec(rows.iter().copied())
            .to_hbm::<m![1], Squares>(&mut device.pdma)
            .await
            .unwrap();
        let columns = launch(turn, (&mut device, &squares))
            .await
            .unwrap()
            .to_host::<m![Lane, Key]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, value) in columns.iter().enumerate() {
            let (lane, key) = (at / 80, at % 80);
            assert_eq!(
                value.to_bits(),
                rows[key * 128 + lane].to_bits(),
                "lane {lane}, key {key}"
            );
        }
    }
}
