//! What each of the six primitives computes, value by value, through the public API.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::ops::primitives::method::{Direct, Main, Sub, Tdma};
use furiosa_opt_kernels::ops::primitives::{
    Across, Along, Contramap, Dense, Down, Each, FlatMap, Fold, Interleave, Map, Monoid, Packets,
    Prefix, Scan, Slices, Unzip, ZipWith,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::{thread::sleep, time::Duration};

axes![Row = 64, Value = 128];
axes![Owner = 8, Pick = 8, Holder = 8, Key = 16];
axes![Chosen = 4, Mask = 4, Step = 16, Lane = 8];
axes![Half = 2, Part = 64];

type Chip = m![1];
type Clusters = m![1 # 2];
type Slices256 = m![1 # 256];
type Hbm<D, E> = HbmTensor<D, Chip, E>;
type Dm<D, E> = DmTensor<D, Chip, Clusters, Slices256, E>;
type Vrf<D, E> = VrfTensor<D, Chip, Clusters, Slices256, E>;
type Table<D> = Hbm<D, m![Row, Value]>;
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

/// A device of `topology`, once other processes leave enough chips free.
fn open(topology: Topology) -> Device {
    loop {
        match Device::new(topology) {
            Err(Error::Device(DeviceError::Reserved(_))) => sleep(Duration::from_millis(50)),
            device => return device.unwrap(),
        }
    }
}

async fn store<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> Hbm<D, E> {
    HostTensor::<D, E>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    tensor: Hbm<D, E>,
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
    Hbm<f32, m![Row]>,
    Hbm<f32, m![Row]>,
    Hbm<f32, m![Value]>,
);

#[device(chip = 1)]
fn floats(device: &mut Device, left: &Table<bf16>, right: &Table<bf16>) -> Floats {
    type Peaks = DmTensor<f32, Chip, Clusters, m![1 # 32, Owner], m![Pick]>;
    type Scores = DmTensor<f32, Chip, Clusters, m![1 # 32, Holder], m![Owner, Pick, Key]>;
    let a = Contramap::<Whole<bf16>, Tdma>::new().forward(device, left);
    let b = Contramap::<Whole<bf16>, Tdma>::new().forward(device, right);
    let mapped = Map::<Whole<f32>>::on(Sub, |x| x.mul(3.0).add(1.0)).forward(device, a.view());
    let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
    let held = Contramap::<Vrf<f32, m![Value]>, Direct<Sub>>::new().forward(device, first);
    let scaled = ZipWith::<Whole<f32>>::on(Main, |x, held| x.fma_neg_scale(held, 0.5))
        .forward(device, (a.view(), &held));
    let summed = ZipWith::<Whole<f32>, Interleave<m![Row, Value / 32], m![Value % 32 / 8]>>::on(
        Main,
        |pair, held| pair.mul(held, ()).zip_add(),
    )
    .forward(device, (a.view(), b.view(), &held));
    let means = Fold::<{ Monoid::Mean }, Dm<f32, m![Row]>, m![Value]>::on(Main, |x| x.square())
        .forward(device, (a.view(), 0.5));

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
    let floor =
        Contramap::<VrfTensor<f32, Chip, Clusters, m![1 # 32, Owner], m![Pick]>, Direct<Sub>>::new(
        )
        .forward(device, floor.view());
    let peaks = Fold::<{ Monoid::Max }, Peaks, Across<m![Owner], Key>>::on(Main, |x| x.mul(0.5))
        .forward(device, (scores.view(), &floor));
    let total = Fold::<{ Monoid::Sum }, Dm<f32, m![Value]>, Each<Row>>::on(Main, |x| x.mul(2.0))
        .forward(device, left.view());
    (
        mapped.to_hbm(&mut device.tdma),
        scaled.to_hbm(&mut device.tdma),
        summed.to_hbm(&mut device.tdma),
        means.to_hbm(&mut device.tdma),
        // SAFETY: an owner's picks are consecutive rows.
        unsafe { peaks.to_hbm::<m![Owner, Pick]>(&mut device.tdma).reshape() },
        total.to_hbm(&mut device.tdma),
    )
}

/// Maps, zips and folds of FP32 streams.
#[tokio::test(flavor = "current_thread")]
async fn maps_zips_and_folds_floats() {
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
    let total = load(&mut device, results.5).await;
    let at = |table: &[bf16], row: usize, value: usize| table[row * 128 + value].to_f32();
    for row in 0..64 {
        let (mut squares, mut peak) = (0.0, FLOOR);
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
            peak = (0.5 * mapped[place]).max(peak);
        }
        assert!(
            (means[row] - (squares / 128.0 + 0.5)).abs() < 1e-5,
            "mean of row {row}"
        );
        assert_eq!(peaks[row], peak, "maximum of row {row}");
    }
    for value in 0..128 {
        let sum: f32 = (0..64).map(|row| 2.0 * at(&left, row, value)).sum();
        assert_eq!(total[value], sum, "sum of value {value} over the rows");
    }
}

type Ordered = (
    Table<f32>,
    Table<f32>,
    Hbm<f32, m![Row]>,
    Hbm<f32, m![Value]>,
    Hbm<f32, m![Row, Part]>,
    Hbm<f32, m![Value]>,
);

#[device(chip = 1)]
fn packets(device: &mut Device, table: &Table<bf16>) -> Ordered {
    type ByRow = Packets<m![Row, Value / 8], m![Value % 8]>;
    type ByValue = Packets<m![Value / 8, Row], m![Value % 8]>;
    let a = Contramap::<Whole<bf16>, Tdma>::new().forward(device, table);
    let doubled = Map::<Whole<f32>, ByValue>::on(Main, |x| x.narrow().mul(2.0).widen())
        .forward(device, a.view());
    let mut live = Whole::<f32>::new();
    live.view_mut().memset(FLOOR, &mut device.sub);
    Map::<Whole<f32>, ByRow>::on(Main, |x| x.narrow().mul(2.0).widen()).forward(
        device,
        (a.view(), live.view_mut(), Prefix::<m![Row]>::new(LIVE)),
    );
    let sums = Fold::<{ Monoid::Sum }, Dm<f32, m![Row]>, Along<Value, ByRow, m![Row], Dense>>::on(
        Main,
        |x| x.narrow(),
        |sum| sum.pad(),
    )
    .forward(device, a.view());
    let columns = Fold::<
        { Monoid::Sum },
        Dm<f32, m![Value]>,
        Down<Row, ByValue, m![Value / 8], m![Value % 8]>,
    >::on(Main, |x| x.narrow(), |sum| sum.widen())
    .forward(device, a.view());
    // SAFETY: a row's halves are consecutive values.
    let halves = unsafe {
        a.view()
            .reshape::<Chip, Clusters, Slices256, m![Row, Half, Part]>()
    };
    let joined =
        ZipWith::<Dm<f32, m![Row, Part]>, Unzip<Half, m![Row], m![Part / 16], 16>>::eights(
            Main,
            |halves, ()| halves.narrow().zip_add().widen(),
        )
        .forward(device, halves);
    // SAFETY: an owner's picks are consecutive rows.
    let owned: DmTensor<bf16, Chip, Clusters, m![1 # 32, Owner], m![Value]> =
        unsafe { table.view().reshape::<Chip, m![Owner, Pick, Value]>() }
            .tile::<m![Pick], 1, m![Owner, Pick = 1 # 8, Value]>(0)
            .to_dm(&mut device.tdma);
    let largest = Fold::<
        { Monoid::Max },
        Dm<f32, m![Value]>,
        Slices<Packets<m![Value / 8], m![Value % 8]>>,
    >::new(Main)
    .forward(device, owned.view());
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
async fn maps_zips_and_folds_in_a_named_order() {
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
    Hbm<i32, m![Row]>,
    Hbm<i32, m![Row]>,
    Hbm<i32, m![Value]>,
    Hbm<i32, m![Step, Lane]>,
);

#[device(chip = 1)]
fn words(
    device: &mut Device,
    left: &Table<i32>,
    right: &Table<i32>,
    masks: &Hbm<i32, m![Mask, Value]>,
    (counts, places): (&Hbm<i32, m![Step, Lane]>, &Hbm<i32, m![Step, Lane]>),
) -> Words {
    let a = Contramap::<Whole<i32>, Tdma>::new().forward(device, left);
    let b = Contramap::<Whole<i32>, Tdma>::new().forward(device, right);
    let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
    let held = Contramap::<Vrf<i32, m![Value]>, Direct<Sub>>::new().forward(device, first);
    let below = [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False];
    let packed = Map::<Whole<i32>>::tagged(Main, below, |x| {
        x.select(NEGATIVE, 6).or(0x100).xor(1).shl(2).add(3)
    })
    .forward(device, a.view());
    let less =
        ZipWith::<Whole<i32>>::on(Main, |x, held| x.lt(held)).forward(device, (a.view(), &held));
    let equal =
        ZipWith::<Whole<i32>>::on(Main, |x, held| x.and(3).eq(held)).forward(device, (a.view(), 2));
    let joined = ZipWith::<Whole<i32>, Interleave<m![Row, Value / 8]>>::words(Main, |pair, ()| {
        pair.zip_or()
    })
    .forward(device, (a.view(), b.view(), ()));
    let sums = Fold::<{ Monoid::Sum }, Dm<i32, m![Row]>, m![Value]>::on(Main, |x| x.mul(2))
        .forward(device, (a.view(), 5));
    let peaks = Fold::<{ Monoid::Max }, Dm<i32, m![Row]>, m![Value]>::on(Main, |x| x.shr(1))
        .forward(device, (packed.view(), 0));
    let masks: Dm<i32, m![Mask, Value]> = masks.to_dm(&mut device.tdma);
    let union =
        Fold::<{ Monoid::BitOr }, Dm<i32, m![Value]>, Each<Mask>>::on(Main, |x| x.and(0xffff))
            .forward(device, masks.view());
    let counts: Dm<i32, m![Step, Lane]> = counts.to_dm(&mut device.tdma);
    let places: Dm<i32, m![Step, Lane]> = places.to_dm(&mut device.tdma);
    let running =
        Scan::<Dm<i32, m![Step, Lane]>>::cumsum().forward(device, (counts.view(), places.view()));
    (
        packed.to_hbm(&mut device.tdma),
        less.to_hbm(&mut device.tdma),
        equal.to_hbm(&mut device.tdma),
        joined.to_hbm(&mut device.tdma),
        sums.to_hbm(&mut device.tdma),
        peaks.to_hbm(&mut device.tdma),
        union.to_hbm(&mut device.tdma),
        running.to_hbm(&mut device.tdma),
    )
}

/// The same primitives over I32 streams: bits, comparisons, saturating sums and running sums.
#[tokio::test(flavor = "current_thread")]
async fn maps_zips_folds_and_scans_words() {
    let mut device = open(words.topology());
    let (left, right) = (integers(64 * 128, 3), integers(64 * 128, 5));
    let bits: Vec<i32> = (0..4 * 128)
        .map(|at| 1 << ((at * 5 + at / 128) % 20))
        .collect();
    let counts = integers(16 * 8, 9);
    let places = (0..16 * 8).map(|at| at / 8).collect();
    let a = store(&mut device, left.clone()).await;
    let b = store(&mut device, right.clone()).await;
    let masks = store(&mut device, bits.clone()).await;
    let steps = (
        &store(&mut device, counts.clone()).await,
        &store(&mut device, places).await,
    );
    let results = launch(words, (&mut device, &a, &b, &masks, steps))
        .await
        .unwrap();
    let packed = load(&mut device, results.0).await;
    let less = load(&mut device, results.1).await;
    let equal = load(&mut device, results.2).await;
    let joined = load(&mut device, results.3).await;
    let sums = load(&mut device, results.4).await;
    let peaks = load(&mut device, results.5).await;
    let union = load(&mut device, results.6).await;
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
        let peak = packed[part].iter().map(|x| x >> 1).max().unwrap();
        assert_eq!(peaks[row], peak, "maximum of row {row}");
    }
    for value in 0..128 {
        let mask = (0..4).fold(0, |mask, row| mask | bits[row * 128 + value] & 0xffff);
        assert_eq!(union[value], mask, "union at {value}");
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

type Rows = Hbm<bf16, m![Chosen, Value]>;
type Moved = (
    Rows,
    Rows,
    Table<bf16>,
    Table<bf16>,
    (Table<bf16>, Table<bf16>),
);

#[device(chip = 1)]
fn moves(
    device: &mut Device,
    table: &Table<bf16>,
    into: Table<bf16>,
    offsets: &Hbm<i32, m![Chosen]>,
    live: &Hbm<i32, m![1]>,
) -> Moved {
    type Tile = DmTensor<bf16, Chip, Clusters, m![Chosen # 256], m![Value]>;
    let live = live.extent::<m![Chosen]>();
    let chosen = FlatMap::<Tile>::new().forward(device, (table, offsets));
    let few = FlatMap::<Tile>::new().forward(device, (table, offsets, Prefix::new(live)));
    let into = FlatMap::<Table<bf16>>::new().forward(device, (into, offsets, chosen.view()));

    let whole = Contramap::<Whole<bf16>, Tdma>::new().forward(device, table);
    let mut stored = Contramap::<Table<bf16>, Tdma>::new().forward(device, &into);
    Contramap::<Table<bf16>, Tdma>::new().forward(
        device,
        (
            whole.view(),
            Prefix::<m![Row]>::new(live),
            stored.view_mut(),
        ),
    );
    let [first, second] =
        Contramap::<[Table<bf16>; 2], Tdma>::new().forward(device, [table, &into]);
    (
        chosen.to_hbm(&mut device.tdma),
        few.to_hbm(&mut device.tdma),
        into,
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
    let into = store(&mut device, before.clone()).await;
    let offsets = CHOSEN.map(|row| (row * 128 * size_of::<bf16>()) as i32);
    let offsets = store(&mut device, offsets.to_vec()).await;
    let live = store(&mut device, vec![LIVE as i32]).await;
    let results = launch(moves, (&mut device, &from, into, &offsets, &live))
        .await
        .unwrap();
    let chosen = load(&mut device, results.0).await;
    let few = load(&mut device, results.1).await;
    let scattered = load(&mut device, results.2).await;
    let stored = load(&mut device, results.3).await;
    let (first, second) = results.4;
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
fn chain(
    device: &mut Device,
    table: &Table<bf16>,
    live: &Hbm<i32, m![1]>,
) -> (Hbm<f32, m![Value]>, Table<f32>) {
    let count = live.extent::<m![Row]>();
    let load = Contramap::<Dm<f32, m![Value]>, Tdma>::new();
    let mut start = Dm::<f32, m![Value]>::new();
    start.view_mut().memset(1.0, &mut device.sub);
    let step = |device: &mut Device, state: Dm<f32, m![Value]>, at: usize| {
        let row: Dm<bf16, m![Value]> = table
            .view()
            .tile::<m![Row], 1, m![Row = 1 # 64, Value]>(at)
            .to_dm(&mut device.tdma);
        let held = Contramap::<Vrf<f32, m![Value]>, Direct<Sub>>::new().forward(device, &state);
        let next = ZipWith::<Dm<f32, m![Value]>>::on(Main, |x, held| x.mul(0.5).add(held))
            .forward(device, (row.view(), &held));
        let kept = Contramap::<Hbm<f32, m![Value]>, Tdma>::new().forward(device, &next);
        (load.forward(device, &kept), next)
    };
    let (state, states) = Scan::<Table<f32>>::steps(step).forward(device, (start, count));
    (state.to_hbm(&mut device.tdma), states)
}

/// A state through a runtime number of steps, and what each step emits.
#[tokio::test(flavor = "current_thread")]
async fn scans_a_runtime_number_of_steps() {
    let mut device = open(chain.topology());
    let table = values(64 * 128, 7);
    let from = store(&mut device, table.clone()).await;
    let live = store(&mut device, vec![LIVE as i32]).await;
    let (state, states) = launch(chain, (&mut device, &from, &live)).await.unwrap();
    let state = load(&mut device, state).await;
    let states = load(&mut device, states).await;
    for value in 0..128 {
        let mut sum = 1.0;
        for step in 0..LIVE {
            sum += 0.5 * table[step * 128 + value].to_f32();
            assert_eq!(
                states[step * 128 + value],
                sum,
                "step {step}, value {value}"
            );
        }
        assert_eq!(state[value], sum, "last state, value {value}");
    }
}

/// The stages that take eight lanes, the fold over slices and the moves of one pass.
mod eights {
    use super::{Chip, Clusters, Dm, Hbm, load, open};
    use furiosa_opt_kernels::Module;
    use furiosa_opt_kernels::ops::primitives::method::{Direct, Main, Sub, Tdma};
    use furiosa_opt_kernels::ops::primitives::{
        Contramap, Fold, Interleave, Map, Monoid, Parts, Ring, Turn, ZipWith,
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

    type Table<D> = Hbm<D, m![Row, Value]>;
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
        Hbm<f32, m![Half, Row, Value]>,
    );

    #[device(chip = 1)]
    fn stages(device: &mut Device, left: &Table<f32>, right: &Table<f32>) -> Staged {
        let a = Contramap::<Whole<f32>, Tdma>::new().forward(device, left);
        let b = Contramap::<Whole<f32>, Tdma>::new().forward(device, right);
        let negative = Map::<VrfTensor<i4, _, _, _, m![Row, Value]>>::tags([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ])
        .forward(device, b.view());
        let hidden = ZipWith::<Whole<f32>>::eights(Main, |x, tags| {
            x.tagged(tags)
                .and(Branched::imm(FIRST, 0.0f32))
                .plus(Branched::imm(FIRST, f32::NEG_INFINITY))
        })
        .forward(device, (a.view(), &negative));
        let held = Contramap::<VrfTensor<f32, _, _, _, m![Row, Value]>, Direct<Sub>>::new()
            .forward(device, b.view());
        let bounded = ZipWith::<Whole<f32>>::eights(Main, |x, held| {
            x.compared([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False])
                .narrow()
                .add(Branched::rf(FIRST, held))
                .mul(2.0)
                .widen()
                .max(-1.5)
                .min(1.5)
        })
        .forward(device, (a.view(), &held));
        let flipped =
            ZipWith::<Whole<f32>>::eights(Main, |x, ()| x.plain().bits().xor(i32::MIN).floats())
                .forward(device, (a.view(), ()));
        let summed =
            ZipWith::<Whole<f32>, Interleave<m![Row, Value / 8]>>::eights(Main, |pair, ()| {
                pair.zip_add()
            })
            .forward(device, (a.view(), b.view(), ()));
        // SAFETY: both scalars are four bytes.
        let bits = unsafe { a.view().reinterpret::<i32, m![Row, Value]>() };
        let clamped = Map::<Whole<i32>>::on(Main, |x| x.sub_sat(i32::MAX).max(-i32::MAX).min(0))
            .forward(device, bits);
        let rounded = Map::<Whole<bf16>>::cast(Main).forward(device, a.view());
        let mut halves: Dm<f32, m![Half, Row, Value]> = DmTensor::new();
        ZipWith::<Whole<f32>>::eights(Main, |x, ()| x.plain().plus(1.0)).forward(
            device,
            (
                a.view(),
                (),
                halves
                    .view_mut()
                    .tile::<m![Half], 1, m![Half = 1 #{!} 2, Row, Value]>(0),
            ),
        );
        Contramap::<Whole<f32>, Direct<Main>>::new().forward(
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
        Hbm<bf16, m![Value, Row]>,
        Hbm<i32, m![Row, Value]>,
        Hbm<f32, m![Owner, Part, Value]>,
        Hbm<bf16, m![Owner, Output]>,
    );

    #[device(chip = 1)]
    fn moves(device: &mut Device, table: &Table<bf16>, places: &Hbm<i32, m![Row]>) -> Moved {
        type Split<E> = DmTensor<f32, Chip, Clusters, m![1 # 8, Owner, Part], E>;
        let rows = Contramap::<Whole<bf16>, Tdma>::new().forward(device, table);
        let turned: Dm<bf16, m![Value, Row]> =
            Contramap::<_, Turn<m![1], m![Value], m![Row], Main>>::new()
                .forward(device, rows.view());
        let places: Dm<i32, m![Row]> = places.to_dm(&mut device.tdma);
        let repeated: Dm<i32, m![Row, Value]> =
            Contramap::<_, Turn<m![1], m![Row], m![Value], Sub>>::new()
                .forward(device, places.view());
        // The first row of values, held by the first slice of every ring of eight.
        let first = rows.view().tile::<m![Row], 1, m![Row = 1 # 16, Value]>(0);
        let mut one: DmTensor<bf16, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![Value]> =
            DmTensor::new();
        first.to_dm_view(&mut device.tdma, one.view_mut());
        let one =
            Map::<DmTensor<f32, _, _, _, m![Value]>>::on(Main, |x| x).forward(device, one.view());
        let copied: Split<m![Value]> =
            Contramap::<_, Ring<8, Sub>>::new().forward(device, one.view());
        let mut parts: Split<m![Output, 1 # 8]> = DmTensor::new();
        parts.view_mut().memset(0.5, &mut device.sub);
        let scale: VrfTensor<f32, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![1 # 8]> = {
            let mut scale: DmTensor<f32, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![1 # 8]> =
                DmTensor::new();
            scale.view_mut().memset(3.0, &mut device.sub);
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, scale.view())
        };
        let whole = Fold::<
            { Monoid::Sum },
            DmTensor<bf16, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![Output]>,
            Parts,
        >::on(Main, |x, scale| x.mul(scale))
        .forward(device, (parts.view(), &scale));
        (
            turned.to_hbm(&mut device.tdma),
            repeated.to_hbm(&mut device.tdma),
            copied.to_hbm(&mut device.tdma),
            whole.to_hbm(&mut device.tdma),
        )
    }

    /// Rows turned to columns, one row's values on every slice of a ring, and parts summed over slices.
    #[tokio::test(flavor = "current_thread")]
    async fn turns_copies_and_sums_over_slices() {
        let mut device = open(moves.topology());
        let table: Vec<bf16> = values(3).into_iter().map(bf16::from_f32).collect();
        let input = HostTensor::<bf16, m![Row, Value]>::from_vec(table.clone());
        let input: Table<bf16> = input.to_hbm(&mut device.pdma).await.unwrap();
        let places =
            HostTensor::<i32, m![Row]>::from_vec((0..16).map(|at| at * 5 - 9).collect::<Vec<_>>());
        let places: Hbm<i32, m![Row]> = places.to_hbm(&mut device.pdma).await.unwrap();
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
