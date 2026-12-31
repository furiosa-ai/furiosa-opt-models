//! What each of the seven primitives computes, value by value, through the public API.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::primitives::Prefix;
use furiosa_opt_kernels::primitives::contract::Nest;
use furiosa_opt_kernels::primitives::contramap::{Fill, upload};
use furiosa_opt_kernels::primitives::order::{Dense, Packets, Turned};
use furiosa_opt_kernels::primitives::reduce::{Along, Down, Slices};
use furiosa_opt_kernels::primitives::zip_with::{Interleave, Unzip};
use furiosa_opt_kernels::primitives::{
    Contract, Keyed, Map, Reduce, Transport, ZipWith, contract, contramap, flat_map, map, reduce,
    scan, zip_with,
};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

axes![Row = 64, Value = 128];
axes![Owner = 8, Pick = 8, Holder = 8, Key = 16];
axes![Chosen = 4, Step = 16, Lane = 8];
axes![Half = 2, Part = 64];

type Chip = m![1];
type Clusters = m![1 # 2];
type Slices256 = m![1 # 256];
type Dram<D, E> = HbmTensor<D, Chip, E>;
type Dm<D, E> = DmTensor<D, Chip, Clusters, Slices256, E>;
type Vrf<D, E> = VrfTensor<D, Chip, Clusters, Slices256, E>;
type Table<D> = Dram<D, m![Row, Value]>;
type Whole<D> = Dm<D, m![Row, Value]>;

const FLOOR: f32 = 1.5;
const CHOSEN: [usize; Chosen::SIZE] = [63, 0, 17, 5];
/// Rows of the chosen, or of a tile, that a runtime count keeps.
const LIVE: usize = 3;
const NEGATIVE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Values from -1 to 1, on a grid that FP32 products of two hold exactly.
fn values(count: usize, seed: usize) -> Vec<bf16> {
    (0..count)
        .map(|at| bf16::from_f32(((at * 37 + seed * 101) % 129) as f32 / 64.0 - 1.0))
        .collect()
}

/// Integers of either sign.
fn integers(count: usize, seed: usize) -> Vec<i32> {
    (0..count)
        .map(|at| ((at * 7919 + seed * 104_729) % 2_003) as i32 - 1_000)
        .collect()
}

async fn store<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> Dram<D, E> {
    HostTensor::<D, E>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    tensor: Dram<D, E>,
) -> Vec<D> {
    tensor
        .to_host::<E>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
}

type Floats = (
    Table<f32>,
    Table<f32>,
    Table<f32>,
    Dram<f32, m![Row]>,
    Dram<f32, m![Row]>,
    Dram<f32, m![Row]>,
    Dram<bf16, m![Row]>,
);

type ByRow = Packets<m![Row, Value / 8], m![Value % 8]>;

#[device(chip = 1)]
fn floats(device: &mut Device, left: &Table<bf16>, right: &Table<bf16>) -> Floats {
    type Peaks = DmTensor<f32, Chip, Clusters, m![1 # 32, Owner], m![Pick]>;
    type Scores = DmTensor<f32, Chip, Clusters, m![1 # 32, Holder], m![Owner, Pick, Key]>;
    let a = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, left);
    let b = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, right);
    let mapped = map(
        device,
        Map::<Whole<f32>, (), { Tu::Sub }>::on(|x| x.mul(3.0).add(1.0)),
        a.view(),
    );
    let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
    let held =
        contramap::<Vrf<f32, m![Value]>, { Transport::Direct(Tu::Sub) }, (), _>(device, first);
    let scaled = zip_with(
        device,
        ZipWith::<Whole<f32>>::on(|x, held| x.mul_add(-0.5, held)),
        (a.view(), &held),
    );
    let summed = zip_with(
        device,
        ZipWith::<Whole<f32>, Interleave<m![Row, Value / 32], m![Value % 32 / 8]>>::with(
            |pair, held| pair.mul(held, ()).zip_add(),
        ),
        (a.view(), b.view(), &held),
    );
    let means = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            Dm<f32, m![Row]>,
            Along<Value, ByRow, m![Row], Turned<m![Row / 2], m![Row % 2]>>,
        >::on(
            |x| x.narrow().square(),
            |sum| sum.div(128.0).pad().plus(0.5),
        ),
        a.view(),
    );

    // SAFETY: owners, picks, holders and keys name the rows and values in another order.
    let ordered = unsafe {
        mapped
            .view()
            .reshape::<Chip, Clusters, Slices256, m![Owner, Pick, Holder, Key]>()
    };
    let mut scores = Scores::new();
    ordered.to_dm_view(&mut device.tdma, scores.view_mut());
    let mut floor = Peaks::new();
    floor.view_mut().memset(FLOOR, &mut device.sub);
    let floor = contramap::<
        VrfTensor<f32, Chip, Clusters, m![1 # 32, Owner], m![Pick]>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, floor.view());
    let peaks = reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            Peaks,
            Slices<
                Packets<m![Pick, Key / 8, Owner], m![Key % 8]>,
                Along<
                    Key,
                    Packets<m![Pick, Key / 8], m![Key % 8]>,
                    m![Pick],
                    Turned<m![Pick / 2], m![Pick % 2]>,
                >,
            >,
        >::on(|x| x.narrow().mul(0.5), |peak| peak.pad().max(&floor)),
        scores.view(),
    );

    type Products<Kept> = Nest<
        Packets<m![Row, Value / 16], m![Value % 16]>,
        Packets<m![Row, Value / 32], m![Value % 32]>,
        Packets<m![Row], m![1]>,
        Packets<m![Row], m![1 # 8], Kept>,
    >;
    let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
    let register = contramap::<
        TrfTensor<bf16, Chip, Clusters, Slices256, m![1], m![Value]>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, first);
    let products = contract(
        device,
        Contract::<Dm<f32, m![Row]>, { Transport::Direct(Tu::Main) }, Products<Dense>>::new(
            LaneMode::Sequential,
        ),
        (a.view(), &register, ()),
    );
    let halved = contract(
        device,
        Contract::<
            Dm<bf16, m![Row]>,
            { Transport::Direct(Tu::Main) },
            Products<Turned<m![Row / 4], m![Row % 4]>>,
        >::then(LaneMode::Sequential, |x| x.scale(0.5).plain().plus(1.0)),
        (a.view(), &register, ()),
    );
    (
        mapped.to_hbm(&mut device.tdma),
        scaled.to_hbm(&mut device.tdma),
        summed.to_hbm(&mut device.tdma),
        means.to_hbm(&mut device.tdma),
        // SAFETY: an owner's picks are consecutive rows.
        unsafe { peaks.to_hbm::<m![Owner, Pick]>(&mut device.tdma).reshape() },
        products.to_hbm(&mut device.tdma),
        halved.to_hbm(&mut device.tdma),
    )
}

/// Maps, zips, reductions and contractions of FP32 streams.
#[tokio::test(flavor = "current_thread")]
async fn maps_zips_reduces_and_contracts_floats() {
    let mut device = open(floats.topology());
    let (left, right) = (values(64 * 128, 7), values(64 * 128, 11));
    let a = store(&mut device, left.clone()).await;
    let b = store(&mut device, right.clone()).await;
    let results = launch(floats, (&mut device, &a, &b)).await.unwrap();
    let mapped = load(&mut device, results.0).await;
    let scaled = load(&mut device, results.1).await;
    let summed = load(&mut device, results.2).await;
    let means = load(&mut device, results.3).await;
    let peaks = load(&mut device, results.4).await;
    let products = load(&mut device, results.5).await;
    let halved = load(&mut device, results.6).await;
    let at = |table: &[bf16], row: usize, value: usize| table[row * 128 + value].to_f32();
    for row in 0..64 {
        let (mut squares, mut peak, mut product) = (0.0, FLOOR, 0.0);
        for value in 0..128 {
            let (a, b, held) = (
                at(&left, row, value),
                at(&right, row, value),
                at(&right, 0, value),
            );
            let place = row * 128 + value;
            assert_eq!(
                mapped[place],
                a * 3.0 + 1.0,
                "map, row {row}, value {value}"
            );
            assert_eq!(
                scaled[place],
                held - a * 0.5,
                "held, row {row}, value {value}"
            );
            assert_eq!(
                summed[place],
                a * held + b,
                "streams, row {row}, value {value}"
            );
            squares += a * a;
            product += a * held;
            peak = (0.5 * mapped[place]).max(peak);
        }
        assert!(
            (means[row] - (squares / 128.0 + 0.5)).abs() < 1e-5,
            "mean of row {row}"
        );
        assert_eq!(peaks[row], peak, "maximum of row {row}");
        assert_eq!(products[row], product, "product of row {row}");
        assert_eq!(
            halved[row],
            bf16::from_f32(product * 0.5 + 1.0),
            "mapped product of row {row}"
        );
    }
}

type Ordered = (
    Table<f32>,
    Table<f32>,
    Dram<f32, m![Row]>,
    Dram<f32, m![Value]>,
    Dram<f32, m![Row, Part]>,
    Dram<f32, m![Value]>,
);

#[device(chip = 1)]
fn packets(device: &mut Device, table: &Table<bf16>) -> Ordered {
    type ByValue = Packets<m![Value / 8, Row], m![Value % 8]>;
    let a = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, table);
    let doubled = map(
        device,
        Map::<Whole<f32>, ByValue>::on(|x| x.narrow().mul(2.0).widen()),
        a.view(),
    );
    let mut live = Whole::<f32>::new();
    live.view_mut().memset(FLOOR, &mut device.sub);
    map(
        device,
        Map::<Whole<f32>, ByRow>::on(|x| x.narrow().mul(2.0).widen()),
        (a.view(), (live.view_mut(), Prefix::<m![Row]>::new(LIVE))),
    );
    let sums = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, Dm<f32, m![Row]>, Along<Value, ByRow, m![Row], Dense>>::on(
            |x| x.narrow(),
            |sum| sum.pad(),
        ),
        a.view(),
    );
    let columns = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            Dm<f32, m![Value]>,
            Down<Row, ByValue, m![Value / 8], m![Value % 8]>,
        >::on(|x| x.narrow(), |sum| sum.widen()),
        a.view(),
    );
    // SAFETY: a row's halves are consecutive values.
    let halves = unsafe {
        a.view()
            .reshape::<Chip, Clusters, Slices256, m![Row, Half, Part]>()
    };
    let joined = zip_with(
        device,
        ZipWith::<Dm<f32, m![Row, Part]>, Unzip<Half, m![Row], m![Part / 16], 16>>::eights(
            |halves| halves.narrow().zip_add().widen(),
        ),
        halves,
    );
    // SAFETY: an owner's picks are consecutive rows.
    let first = unsafe { table.view().reshape::<Chip, m![Owner, Pick, Value]>() }
        .tile::<m![Pick], 1, m![Owner, Pick = 1 # 8, Value]>(0);
    let owned = contramap::<
        DmTensor<bf16, Chip, Clusters, m![1 # 32, Owner], m![Value]>,
        { Transport::Tdma },
        (),
        _,
    >(device, first);
    let largest = reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            Dm<f32, m![Value]>,
            Slices<Packets<m![Value / 8], m![Value % 8]>>,
        >::new(),
        owned.view(),
    );
    (
        doubled.to_hbm(&mut device.tdma),
        live.to_hbm(&mut device.tdma),
        sums.to_hbm(&mut device.tdma),
        columns.to_hbm(&mut device.tdma),
        joined.to_hbm(&mut device.tdma),
        largest.to_hbm(&mut device.tdma),
    )
}

/// Passes that name the order of their packets compute what the default order does.
#[tokio::test(flavor = "current_thread")]
async fn maps_zips_and_reduces_in_a_named_order() {
    let mut device = open(packets.topology());
    let table = values(64 * 128, 7);
    let a = store(&mut device, table.clone()).await;
    let results = launch(packets, (&mut device, &a)).await.unwrap();
    let doubled = load(&mut device, results.0).await;
    let live = load(&mut device, results.1).await;
    let sums = load(&mut device, results.2).await;
    let columns = load(&mut device, results.3).await;
    let joined = load(&mut device, results.4).await;
    let largest = load(&mut device, results.5).await;
    let at = |row: usize, value: usize| table[row * 128 + value].to_f32();
    for row in 0..64 {
        for value in 0..128 {
            let (place, twice) = (row * 128 + value, 2.0 * at(row, value));
            assert_eq!(doubled[place], twice, "map, row {row}, value {value}");
            let kept = if row < LIVE { twice } else { FLOOR };
            assert_eq!(live[place], kept, "live rows, row {row}, value {value}");
        }
        let sum: f32 = (0..128).map(|value| at(row, value)).sum();
        assert_eq!(sums[row], sum, "sum of row {row}");
        for part in 0..64 {
            let want = at(row, part) + at(row, 64 + part);
            assert_eq!(
                joined[row * 64 + part],
                want,
                "halves, row {row}, part {part}"
            );
        }
    }
    for value in 0..128 {
        let sum: f32 = (0..64).map(|row| at(row, value)).sum();
        assert_eq!(columns[value], sum, "sum of value {value}");
        let peak = (0..8)
            .map(|owner| at(8 * owner, value))
            .fold(f32::MIN, f32::max);
        assert_eq!(
            largest[value], peak,
            "maximum of value {value} over the slices"
        );
    }
}

type Words = (
    Table<i32>,
    Table<i32>,
    Table<i32>,
    Table<i32>,
    Dram<i32, m![Row]>,
    Dram<i32, m![Row]>,
    Dram<i32, m![Row]>,
    Dram<i32, m![Step, Lane]>,
);

#[device(chip = 1)]
fn words(
    device: &mut Device,
    left: &Table<i32>,
    right: &Table<i32>,
    counts: &Dram<i32, m![Step, Lane]>,
) -> Words {
    let a = contramap::<Whole<i32>, { Transport::Tdma }, (), _>(device, left);
    let b = contramap::<Whole<i32>, { Transport::Tdma }, (), _>(device, right);
    let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
    let held =
        contramap::<Vrf<i32, m![Value]>, { Transport::Direct(Tu::Sub) }, (), _>(device, first);
    let below = [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False];
    let packed = map(
        device,
        Map::<Whole<i32>>::tagged(below, |x| {
            x.select(NEGATIVE, 6).or(0x100).xor(1).shl(2).add(3)
        }),
        a.view(),
    );
    let less = zip_with(
        device,
        ZipWith::<Whole<i32>>::words(|x, held| x.sub(held).shr1(31)),
        (a.view(), &held),
    );
    let equal = zip_with(
        device,
        ZipWith::<Whole<i32>>::words(|x, held| x.and(3).xor(held).sub(1).shr1(31)),
        (a.view(), 2),
    );
    let joined = zip_with(
        device,
        ZipWith::<Whole<i32>, Interleave<m![Row, Value / 8]>>::words(|pair| pair.zip_or()),
        (a.view(), b.view()),
    );
    type Rows = Along<Value, ByRow, m![Row], Dense>;
    let sums = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, Dm<i32, m![Row]>, Rows>::words(
            |x| x.mul(2).narrow(),
            |sum| sum.pad().plus(5),
        ),
        a.view(),
    );
    let peaks = reduce(
        device,
        Reduce::<{ ReduceOp::Max }, Dm<i32, m![Row]>, Rows>::words(
            |x| x.shr(1).narrow(),
            |peak| peak.pad(),
        ),
        packed.view(),
    );
    let least = reduce(
        device,
        Reduce::<{ ReduceOp::Min }, Dm<i32, m![Row]>, Rows>::words(|x| x.narrow(), |x| x.pad()),
        a.view(),
    );
    let counts = contramap::<Dm<i32, m![Step, Lane]>, { Transport::Tdma }, (), _>(device, counts);
    let running = scan(device, counts.view());
    (
        packed.to_hbm(&mut device.tdma),
        less.to_hbm(&mut device.tdma),
        equal.to_hbm(&mut device.tdma),
        joined.to_hbm(&mut device.tdma),
        sums.to_hbm(&mut device.tdma),
        peaks.to_hbm(&mut device.tdma),
        least.to_hbm(&mut device.tdma),
        running.to_hbm(&mut device.tdma),
    )
}

/// The same primitives over I32 streams: bits, comparisons, saturating sums and running sums.
#[tokio::test(flavor = "current_thread")]
async fn maps_zips_reduces_and_scans_words() {
    let mut device = open(words.topology());
    let (left, right) = (integers(64 * 128, 3), integers(64 * 128, 5));
    let counts = integers(16 * 8, 9);
    let a = store(&mut device, left.clone()).await;
    let b = store(&mut device, right.clone()).await;
    let steps = store(&mut device, counts.clone()).await;
    let results = launch(words, (&mut device, &a, &b, &steps)).await.unwrap();
    let packed = load(&mut device, results.0).await;
    let less = load(&mut device, results.1).await;
    let equal = load(&mut device, results.2).await;
    let joined = load(&mut device, results.3).await;
    let sums = load(&mut device, results.4).await;
    let peaks = load(&mut device, results.5).await;
    let least = load(&mut device, results.6).await;
    let running = load(&mut device, results.7).await;
    for (place, &a) in left.iter().enumerate() {
        let kept = if a < 0 { 6 } else { a };
        assert_eq!(
            packed[place],
            (((kept | 0x100) ^ 1) << 2) + 3,
            "map at {place}"
        );
        assert_eq!(
            less[place],
            i32::from(a < right[place % 128]),
            "less at {place}"
        );
        assert_eq!(equal[place], i32::from(a & 3 == 2), "equal at {place}");
        assert_eq!(joined[place], a | right[place], "streams at {place}");
    }
    for row in 0..64 {
        let part = row * 128..(row + 1) * 128;
        let sum: i32 = left[part.clone()].iter().map(|a| 2 * a).sum();
        assert_eq!(sums[row], sum + 5, "sum of row {row}");
        let peak = packed[part.clone()].iter().map(|x| x >> 1).max().unwrap();
        assert_eq!(peaks[row], peak, "maximum of row {row}");
        assert_eq!(
            least[row],
            *left[part].iter().min().unwrap(),
            "minimum of row {row}"
        );
    }
    for lane in 0..8 {
        let mut sum = 0;
        for step in 0..16 {
            sum += counts[step * 8 + lane];
            assert_eq!(
                running[step * 8 + lane],
                sum,
                "running sum of lane {lane} at {step}"
            );
        }
    }
}

type Rows = Dram<bf16, m![Chosen, Value]>;
type Moved = (Rows, Rows, Table<bf16>, (Table<bf16>, Table<bf16>));

#[device(chip = 1)]
fn moves(
    device: &mut Device,
    table: &Table<bf16>,
    into: &mut Table<bf16>,
    offsets: &Dram<i32, m![Chosen]>,
    live: &Dram<i32, m![1]>,
) -> Moved {
    type Tile = DmTensor<bf16, Chip, Clusters, m![Chosen # 256], m![Value]>;
    let live = live.extent::<m![Chosen]>();
    let chosen = flat_map::<Tile, Keyed<m![Row], m![Value]>, _>(device, (table, offsets));
    let few =
        flat_map::<Tile, Keyed<m![Row], m![Value]>, _>(device, (table, offsets, Prefix::new(live)));
    flat_map::<Table<bf16>, Keyed<m![Row], m![Value]>, _>(
        device,
        (into.view_mut(), offsets, chosen.view()),
    );

    let whole = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, table);
    let mut stored = contramap::<Table<bf16>, { Transport::Tdma }, (), _>(device, &*into);
    contramap::<Table<bf16>, { Transport::Tdma }, (), _>(
        device,
        (
            whole.view(),
            Prefix::<m![Row]>::new(live),
            stored.view_mut(),
        ),
    );
    let [first, second] =
        contramap::<[Table<bf16>; 2], { Transport::Tdma }, (), _>(device, [table, &*into]);
    (
        chosen.to_hbm(&mut device.tdma),
        few.to_hbm(&mut device.tdma),
        stored,
        (first, second),
    )
}

/// Rows gathered and scattered by index, the first rows of a runtime count, and a batch.
#[tokio::test(flavor = "current_thread")]
async fn moves_the_rows_that_indices_and_counts_name() {
    let mut device = open(moves.topology());
    let (table, before) = (values(64 * 128, 7), values(64 * 128, 13));
    let from = store(&mut device, table.clone()).await;
    let mut into = store(&mut device, before.clone()).await;
    let offsets = CHOSEN.map(|row| (row * 128 * size_of::<bf16>()) as i32);
    let offsets = store(&mut device, offsets.to_vec()).await;
    let live = store(&mut device, vec![LIVE as i32]).await;
    let results = launch(moves, (&mut device, &from, &mut into, &offsets, &live))
        .await
        .unwrap();
    let chosen = load(&mut device, results.0).await;
    let few = load(&mut device, results.1).await;
    let scattered = load(&mut device, into).await;
    let stored = load(&mut device, results.2).await;
    let (first, second) = results.3;
    let copies = [
        load(&mut device, first).await,
        load(&mut device, second).await,
    ];
    let row = |table: &[bf16], row: usize| table[row * 128..(row + 1) * 128].to_vec();
    for (place, &from) in CHOSEN.iter().enumerate() {
        assert_eq!(row(&chosen, place), row(&table, from), "chosen {place}");
        if place < LIVE {
            assert_eq!(row(&few, place), row(&table, from), "live chosen {place}");
        }
    }
    for at in 0..64 {
        let expected = if CHOSEN.contains(&at) {
            &table
        } else {
            &before
        };
        assert_eq!(row(&scattered, at), row(expected, at), "scattered row {at}");
        let expected = if at < LIVE { &table } else { &scattered };
        assert_eq!(row(&stored, at), row(expected, at), "stored row {at}");
    }
    assert_eq!(copies, [table, scattered], "a batch");
}

#[device(chip = 1)]
fn parts(
    device: &mut Device,
    table: &Table<bf16>,
    other: &Table<bf16>,
    offsets: &Dram<i32, m![Chosen]>,
    live: &Dram<i32, m![1]>,
) -> (Table<bf16>, Rows, Rows) {
    type Tile = DmTensor<bf16, Chip, Clusters, m![Chosen # 256], m![Value]>;
    type One = m![Row = 1 # 64, Value];
    type OneMut = m![Row = 1 #{!} 64, Value];
    let mut stored = contramap::<Table<bf16>, { Transport::Tdma }, (), _>(device, table);
    let mut landed = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, table);
    let mut copied = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, table);
    let from = table.view().tile::<m![Row], 1, One>(5);
    let into = stored.view_mut().tile::<m![Row], 1, OneMut>(1);
    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    let from = stored.view().tile::<m![Row], 1, One>(1);
    let into = landed.view_mut().tile::<m![Row], 1, OneMut>(2);
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    let from = landed.view().tile::<m![Row], 1, One>(2);
    let into = copied.view_mut().tile::<m![Row], 1, OneMut>(3);
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    let from = copied.view().tile::<m![Row], 1, One>(3);
    let into = stored.view_mut().tile::<m![Row], 1, OneMut>(4);
    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (from, into));

    let live = live.extent::<m![Chosen]>();
    let mut whole = Tile::new();
    flat_map::<Tile, Keyed<m![Row], m![Value]>, _>(device, (other, offsets, whole.view_mut()));
    let mut few = Tile::new();
    let first = Prefix::new(live);
    flat_map::<Tile, Keyed<m![Row], m![Value]>, _>(device, (table, offsets, first, few.view_mut()));
    (
        stored,
        whole.to_hbm(&mut device.tdma),
        few.to_hbm(&mut device.tdma),
    )
}

/// A row copied through a part of every memory, and rows gathered into a part.
#[tokio::test(flavor = "current_thread")]
async fn copies_and_gathers_into_parts() {
    let mut device = open(parts.topology());
    let (table, other) = (values(64 * 128, 7), values(64 * 128, 13));
    let from = store(&mut device, table.clone()).await;
    let beside = store(&mut device, other.clone()).await;
    let offsets = CHOSEN.map(|row| (row * 128 * size_of::<bf16>()) as i32);
    let offsets = store(&mut device, offsets.to_vec()).await;
    let live = store(&mut device, vec![LIVE as i32]).await;
    let results = launch(parts, (&mut device, &from, &beside, &offsets, &live))
        .await
        .unwrap();
    let stored = load(&mut device, results.0).await;
    let whole = load(&mut device, results.1).await;
    let few = load(&mut device, results.2).await;
    let row = |table: &[bf16], row: usize| table[row * 128..(row + 1) * 128].to_vec();
    for at in 0..64 {
        let from = if at == 1 || at == 4 { 5 } else { at };
        assert_eq!(row(&stored, at), row(&table, from), "stored row {at}");
    }
    for (place, &from) in CHOSEN.iter().enumerate() {
        assert_eq!(row(&whole, place), row(&other, from), "gathered {place}");
        if place < LIVE {
            assert_eq!(row(&few, place), row(&table, from), "live gathered {place}");
        }
    }
}

type Filled = (
    Table<f32>,
    Table<bf16>,
    Table<i32>,
    Table<bf16>,
    Table<f32>,
    Table<f8e4m3>,
);

#[device(chip = 1)]
fn fills(device: &mut Device, table: &Table<f32>) -> Filled {
    const ONE: u32 = bf16::from_f32(1.0).to_bits() as u32;
    const FILL: Transport = Transport::Direct(Tu::Sub);
    type One = m![Row = 1 #{!} 64, Value];
    let floor = contramap::<Whole<f32>, { FILL }, (), _>(device, Fill::<{ FLOOR.to_bits() }>);
    let ones = contramap::<Whole<bf16>, { FILL }, (), _>(device, Fill::<ONE>);
    let mut marks = contramap::<Whole<i32>, { FILL }, (), _>(device, Fill::<1>);
    contramap::<DmTensor<_, _, _, _, _>, { FILL }, (), _>(
        device,
        (
            Fill::<{ -7_i32 as u32 }>,
            marks.view_mut().tile::<m![Row], 1, One>(LIVE),
        ),
    );
    let source = contramap::<Whole<f32>, { Transport::Tdma }, (), _>(device, table);
    let rounded = map(device, Map::<Whole<bf16>>::cast(), source.view());
    let narrow = map(device, Map::<Whole<f8e4m3>>::round(), source);
    let source = contramap::<Whole<f32>, { Transport::Tdma }, (), _>(device, table);
    let same = map(device, Map::<Whole<f32>>::round(), source);
    (
        floor.to_hbm(&mut device.tdma),
        ones.to_hbm(&mut device.tdma),
        marks.to_hbm(&mut device.tdma),
        rounded.to_hbm(&mut device.tdma),
        same.to_hbm(&mut device.tdma),
        narrow.to_hbm(&mut device.tdma),
    )
}

/// A constant fills a tensor of its own or a part of one, and a tensor rounds to what stores it.
#[tokio::test(flavor = "current_thread")]
async fn fills_a_tensor_or_a_part_and_rounds() {
    let mut device = open(fills.topology());
    let table: Vec<f32> = (0..64 * 128)
        .map(|at| ((at * 37) % 1031) as f32 / 257.0 - 2.0)
        .collect();
    let input = store(&mut device, table.clone()).await;
    let results = launch(fills, (&mut device, &input)).await.unwrap();
    assert_eq!(load(&mut device, results.0).await, [FLOOR; 64 * 128]);
    let one = bf16::from_f32(1.0);
    assert_eq!(load(&mut device, results.1).await, [one; 64 * 128]);
    let marks = load(&mut device, results.2).await;
    let rounded = load(&mut device, results.3).await;
    let same = load(&mut device, results.4).await;
    let narrow = load(&mut device, results.5).await;
    for (at, &value) in table.iter().enumerate() {
        let mark = if at / 128 == LIVE { -7 } else { 1 };
        assert_eq!(marks[at], mark, "mark, place {at}");
        assert_eq!(rounded[at], bf16::from_f32(value), "cast, place {at}");
        assert_eq!(same[at], value, "FP32, place {at}");
        assert_eq!(narrow[at], f8e4m3::from_f32(value), "FP8, place {at}");
    }
}

/// A host's values reach HBM in the order that the tensor there has.
#[tokio::test(flavor = "current_thread")]
async fn uploads_the_values_of_a_host() {
    let mut device = open(fills.topology());
    let table = integers(64 * 128, 3);
    let host = HostTensor::<i32, m![Row, Value]>::from_vec(table.clone());
    let same: Table<i32> = upload(&mut device, &host).await.unwrap();
    let turned: Dram<i32, m![Value, Row]> = upload(&mut device, &host).await.unwrap();
    assert_eq!(load(&mut device, same).await, table);
    let turned = load(&mut device, turned).await;
    for (at, &value) in table.iter().enumerate() {
        let (row, column) = (at / 128, at % 128);
        assert_eq!(
            turned[column * 64 + row],
            value,
            "row {row}, value {column}"
        );
    }
}

/// The stages that take eight lanes, the reduction over slices and the moves of one pass.
mod eights {
    use super::{Chip, Clusters, Dm, Dram, load, open};
    use furiosa_opt_kernels::primitives::contramap::Columns;
    use furiosa_opt_kernels::primitives::order::{Packets, Turned};
    use furiosa_opt_kernels::primitives::reduce::Slices;
    use furiosa_opt_kernels::primitives::zip_with::Interleave;
    use furiosa_opt_kernels::primitives::{
        Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with,
    };
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![
        Row = 16,
        Value = 32,
        Half = 2,
        Owner = 4,
        Part = 8,
        Output = 4
    ];

    type Table<D> = Dram<D, m![Row, Value]>;
    type Whole<D> = Dm<D, m![Row, Value]>;

    /// The first comparison held.
    const FIRST: TagGuard =
        TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

    fn values(seed: usize) -> Vec<f32> {
        (0..Row::SIZE * Value::SIZE)
            .map(|at| ((at * 37 + seed * 101) % 129) as f32 / 64.0 - 1.0)
            .collect()
    }

    type Staged = (
        Table<f32>,
        Table<f32>,
        Table<f32>,
        Table<f32>,
        Table<i32>,
        Table<bf16>,
        Dram<f32, m![Half, Row, Value]>,
    );

    #[device(chip = 1)]
    fn stages(device: &mut Device, left: &Table<f32>, right: &Table<f32>) -> Staged {
        let a = contramap::<Whole<f32>, { Transport::Tdma }, (), _>(device, left);
        let b = contramap::<Whole<f32>, { Transport::Tdma }, (), _>(device, right);
        let negative = map(
            device,
            Map::<VrfTensor<i4, _, _, _, m![Row, Value]>>::tags([
                Cmp::Less(0.0f32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            b.view(),
        );
        let hidden = zip_with(
            device,
            ZipWith::<Whole<f32>>::eights(|x, tags| {
                x.tagged(tags)
                    .and(Branched::imm(FIRST, 0.0f32))
                    .plus(Branched::imm(FIRST, f32::NEG_INFINITY))
            }),
            (a.view(), &negative),
        );
        let held = contramap::<
            VrfTensor<f32, _, _, _, m![Row, Value]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, b.view());
        let bounded = zip_with(
            device,
            ZipWith::<Whole<f32>>::eights(|x, held| {
                x.compared([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False])
                    .narrow()
                    .add(Branched::rf(FIRST, held))
                    .mul(2.0)
                    .widen()
                    .max(-1.5)
                    .min(1.5)
            }),
            (a.view(), &held),
        );
        let flipped = zip_with(
            device,
            ZipWith::<Whole<f32>>::eights(|x, ()| x.plain().bits().xor(i32::MIN).floats()),
            (a.view(), ()),
        );
        let summed = zip_with(
            device,
            ZipWith::<Whole<f32>, Interleave<m![Row, Value / 8]>>::eights(|pair| pair.zip_add()),
            (a.view(), b.view()),
        );
        // SAFETY: both scalars are four bytes.
        let bits = unsafe { a.view().reinterpret::<i32, m![Row, Value]>() };
        let clamped = map(
            device,
            Map::<Whole<i32>>::words(|x| x.sub_sat(i32::MAX).max(-i32::MAX).min(0)),
            bits,
        );
        let rounded = map(device, Map::<Whole<bf16>>::cast(), a.view());
        let mut halves: Dm<f32, m![Half, Row, Value]> = DmTensor::new();
        zip_with(
            device,
            ZipWith::<Whole<f32>>::eights(|x, ()| x.plain().plus(1.0)),
            (
                a.view(),
                (),
                halves
                    .view_mut()
                    .tile::<m![Half], 1, m![Half = 1 #{!} 2, Row, Value]>(0),
            ),
        );
        contramap::<Whole<f32>, { Transport::Direct(Tu::Main) }, (), _>(
            device,
            (
                b.view(),
                halves
                    .view_mut()
                    .tile::<m![Half], 1, m![Half = 1 #{!} 2, Row, Value]>(1),
            ),
        );
        (
            hidden.to_hbm(&mut device.tdma),
            bounded.to_hbm(&mut device.tdma),
            flipped.to_hbm(&mut device.tdma),
            summed.to_hbm(&mut device.tdma),
            clamped.to_hbm(&mut device.tdma),
            rounded.to_hbm(&mut device.tdma),
            halves.to_hbm(&mut device.tdma),
        )
    }

    /// Tags, bits and bounds around the arithmetic, and results into a part of a tensor.
    #[tokio::test(flavor = "current_thread")]
    async fn maps_and_zips_packets_of_eight() {
        let mut device = open(stages.topology());
        let (left, right) = (values(7), values(11));
        let a = HostTensor::<f32, m![Row, Value]>::from_vec(left.clone());
        let a: Table<f32> = a.to_hbm(&mut device.pdma).await.unwrap();
        let b = HostTensor::<f32, m![Row, Value]>::from_vec(right.clone());
        let b: Table<f32> = b.to_hbm(&mut device.pdma).await.unwrap();
        let results = launch(stages, (&mut device, &a, &b)).await.unwrap();
        let hidden = load(&mut device, results.0).await;
        let bounded = load(&mut device, results.1).await;
        let flipped = load(&mut device, results.2).await;
        let summed = load(&mut device, results.3).await;
        let clamped = load(&mut device, results.4).await;
        let rounded = load(&mut device, results.5).await;
        let halves = load(&mut device, results.6).await;
        for (at, (&a, &b)) in left.iter().zip(&right).enumerate() {
            let seen = if b < 0.0 { f32::NEG_INFINITY } else { a };
            assert_eq!(hidden[at], seen, "tagged, place {at}");
            let moved = if a < 0.0 { a + b } else { a };
            assert_eq!(
                bounded[at],
                (2.0 * moved).clamp(-1.5, 1.5),
                "bounds, place {at}"
            );
            assert_eq!(flipped[at], -a, "bits, place {at}");
            assert_eq!(summed[at], a + b, "pair, place {at}");
            let bits = (a.to_bits() as i32).saturating_sub(i32::MAX);
            assert_eq!(clamped[at], bits.clamp(-i32::MAX, 0), "I32, place {at}");
            assert_eq!(rounded[at], bf16::from_f32(a), "cast, place {at}");
            assert_eq!(halves[at], a + 1.0, "stream into a part, place {at}");
            assert_eq!(halves[left.len() + at], b, "copy into a part, place {at}");
        }
    }

    type Moved = (
        Dram<bf16, m![Value, Row]>,
        Dram<i32, m![Row, Value]>,
        Dram<f32, m![Owner, Part, Value]>,
        Dram<bf16, m![Owner, Output]>,
    );

    #[device(chip = 1)]
    fn moves(device: &mut Device, table: &Table<bf16>, places: &Dram<i32, m![Row]>) -> Moved {
        type Split<E> = DmTensor<f32, Chip, Clusters, m![1 # 8, Owner, Part], E>;
        let rows = contramap::<Whole<bf16>, { Transport::Tdma }, (), _>(device, table);
        let turned: Dm<bf16, m![Value, Row]> = contramap::<
            _,
            { Transport::Te(Tu::Main) },
            Columns<bf16, m![1], m![Value], m![Row]>,
            _,
        >(device, rows.view());
        let places = contramap::<Dm<i32, m![Row]>, { Transport::Tdma }, (), _>(device, places);
        let repeated: Dm<i32, m![Row, Value]> =
            contramap::<_, { Transport::Te(Tu::Sub) }, Columns<i32, m![1], m![Row], m![Value]>, _>(
                device,
                places.view(),
            );
        // The first row of values, held by the first slice of every ring of eight.
        let first = rows.view().tile::<m![Row], 1, m![Row = 1 # 16, Value]>(0);
        let mut one: DmTensor<bf16, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![Value]> =
            DmTensor::new();
        first.to_dm_view(&mut device.tdma, one.view_mut());
        let one = map(
            device,
            Map::<DmTensor<f32, _, _, _, m![Value]>>::on(|x| x),
            one.view(),
        );
        let copied: Split<m![Value]> =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                (one.view(), SwitchConfig::CustomBroadcast { ring_size: 8 }),
            );
        let mut parts: Split<m![Output, 1 # 8]> = DmTensor::new();
        parts.view_mut().memset(0.5, &mut device.sub);
        let scale: VrfTensor<f32, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![1 # 8]> = {
            let mut scale: DmTensor<f32, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![1 # 8]> =
                DmTensor::new();
            scale.view_mut().memset(3.0, &mut device.sub);
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                scale.view(),
            )
        };
        let whole = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![Output]>,
                Slices<Packets<m![Output], m![1 # 8], Turned<m![1], m![Output]>>>,
            >::after(|x| x.first().mul(&scale).pad()),
            parts.view(),
        );
        (
            turned.to_hbm(&mut device.tdma),
            repeated.to_hbm(&mut device.tdma),
            copied.to_hbm(&mut device.tdma),
            whole.to_hbm(&mut device.tdma),
        )
    }

    /// Rows turned to columns, one row's values on every slice of a ring, and parts summed over
    /// slices.
    #[tokio::test(flavor = "current_thread")]
    async fn turns_copies_and_sums_over_slices() {
        let mut device = open(moves.topology());
        let table: Vec<bf16> = values(3).into_iter().map(bf16::from_f32).collect();
        let input = HostTensor::<bf16, m![Row, Value]>::from_vec(table.clone());
        let input: Table<bf16> = input.to_hbm(&mut device.pdma).await.unwrap();
        let places =
            HostTensor::<i32, m![Row]>::from_vec((0..16).map(|at| at * 5 - 9).collect::<Vec<_>>());
        let places: Dram<i32, m![Row]> = places.to_hbm(&mut device.pdma).await.unwrap();
        let results = launch(moves, (&mut device, &input, &places)).await.unwrap();
        let turned = load(&mut device, results.0).await;
        let repeated = load(&mut device, results.1).await;
        let copied = load(&mut device, results.2).await;
        let whole = load(&mut device, results.3).await;
        for row in 0..Row::SIZE {
            for value in 0..Value::SIZE {
                let place = row * Value::SIZE + value;
                assert_eq!(
                    turned[value * Row::SIZE + row],
                    table[place],
                    "turn, {row}, {value}"
                );
                assert_eq!(
                    repeated[place],
                    row as i32 * 5 - 9,
                    "repeat, {row}, {value}"
                );
            }
        }
        for (at, &copy) in copied.iter().enumerate() {
            assert_eq!(copy, table[at % Value::SIZE].to_f32(), "ring, place {at}");
        }
        assert_eq!(
            whole,
            [bf16::from_f32(12.0); Owner::SIZE * Output::SIZE],
            "eight halves, three times"
        );
    }
}
