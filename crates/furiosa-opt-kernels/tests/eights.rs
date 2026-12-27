//! What the eight-lane stages, the fold over slices and the moves of one pass compute, value by
//! value, through the public API.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::ops::primitives::method::{Direct, Main, Sub, Tdma};
use furiosa_opt_kernels::ops::primitives::{
    Contramap, Fold, Interleave, Map, Monoid, Parts, Ring, Turn, ZipWith,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::{thread::sleep, time::Duration};

axes![
    Row = 16,
    Value = 32,
    Half = 2,
    Owner = 4,
    Part = 8,
    Output = 4
];

type Chip = m![1];
type Clusters = m![1 # 2];
type Slices = m![1 # 256];
type Hbm<D, E> = HbmTensor<D, Chip, E>;
type Dm<D, E> = DmTensor<D, Chip, Clusters, Slices, E>;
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

/// A device of `topology`, once other processes leave enough chips free.
fn open(topology: Topology) -> Device {
    loop {
        match Device::new(topology) {
            Err(Error::Device(DeviceError::Reserved(_))) => sleep(Duration::from_millis(50)),
            device => return device.unwrap(),
        }
    }
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    tensor: Hbm<D, E>,
) -> Vec<D> {
    let host = tensor.to_host::<E>(&mut device.pdma).await;
    host.unwrap().into_vec()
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
    let summed = ZipWith::<Whole<f32>, Interleave<m![Row, Value / 8]>>::eights(Main, |pair, ()| {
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
        Contramap::<_, Turn<m![1], m![Value], m![Row], Main>>::new().forward(device, rows.view());
    let places: Dm<i32, m![Row]> = places.to_dm(&mut device.tdma);
    let repeated: Dm<i32, m![Row, Value]> =
        Contramap::<_, Turn<m![1], m![Row], m![Value], Sub>>::new().forward(device, places.view());
    // The first row of values, held by the first slice of every ring of eight.
    let first = rows.view().tile::<m![Row], 1, m![Row = 1 # 16, Value]>(0);
    let mut one: DmTensor<bf16, Chip, Clusters, m![1 # 8, Owner, 1 # 8], m![Value]> =
        DmTensor::new();
    first.to_dm_view(&mut device.tdma, one.view_mut());
    let one = Map::<DmTensor<f32, _, _, _, m![Value]>>::on(Main, |x| x).forward(device, one.view());
    let copied: Split<m![Value]> = Contramap::<_, Ring<8, Sub>>::new().forward(device, one.view());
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
