//! The five primitives a tensor op is written in, each a [`Module`](crate::Module).
//!
//! - [`Contramap`] moves values without computing any: its destination names where every value
//!   comes from, and its method is a route over an engine, such as `Switch<Sub>`.
//! - [`Map`], [`ZipWith`] and [`Fold`] are one Tensor Unit command each. A stage function gives the
//!   command its arithmetic, as a map over an FP32 stream of [`Lanes`].
//! - [`FlatMap`] reads a run of values for every index that a tensor holds at run time.
//!
//! Stage functions compose inside one command: `|x| g(f(x))` is still one pass, and the stream's
//! type refuses a stage the vector engine has already passed.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::{Standalone, Way::Way4};
use furiosa_opt_std::prelude::*;

use crate::tensor::map::{ConstMap, ConstMapping};
use core::marker::PhantomData;

pub use contramap::{Contramap, at, at_mut};
pub use flat_map::FlatMap;
pub(crate) use float::{Finite, Float};
pub use fold::{Across, Dot, Fold, Monoid, SliceReduce};
pub use map::Map;
pub(crate) use zip_with::Term;
pub use zip_with::{Turns, ZipWith};

pub mod contract;
pub mod contramap;
mod flat_map;
mod float;
mod fold;
mod map;
mod zip_with;

/// An FP32 stream four lanes wide, `Time` packets of `Packet`, past stage `P` of the vector engine.
pub type Lanes<
    'l,
    const T: Tu,
    P,
    X,
    C,
    S,
    Time,
    Packet,
    H = Fresh,
    K = Standalone,
    const O: VeOrder = { IntraFirst },
> = VectorTensor<'l, T, P, f32, X, C, S, Time, Packet, H, O, K, { Way4 }>;

/// Values of `D` a fetch of `E` takes a packet: 16 where they are two bytes each and lie together.
#[derive(Clone, Debug)]
struct Fetched<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: ConstMapping> AxisName for Fetched<D, E> {
    const NAME: Ident = Ident::new("Fetched");
    const SIZE: usize = if D::BITS == 16 && innermost_divisible(E::MAP, 16) {
        16
    } else {
        8
    };
}

pub(crate) const fn innermost_divisible(map: ConstMap, factor: usize) -> bool {
    let Some((_, tail)) = map.try_split_tail(factor) else {
        return false;
    };
    let mut divisor = 2;
    while divisor < factor {
        if let Some((hi, lo)) = tail.try_split_tail(divisor)
            && !hi.shares_axis(lo)
        {
            return false;
        }
        divisor *= 2;
    }
    true
}

/// The unit that contracts; its vector engine waits while a contraction reduces.
pub const fn main() -> impl Fn(&mut Device) -> &mut TuContext<{ Tu::Main }> {
    |device| &mut device.main
}

/// The unit that also fills registers.
pub const fn sub() -> impl Fn(&mut Device) -> &mut TuContext<{ Tu::Sub }> {
    |device| &mut device.sub
}

/// The FP32 stream of `E` that `input` holds, four lanes wide.
fn lanes<'l, const T: Tu, A: Float, X: M, C: M, S: M, Source: M, E: ConstMapping>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, A, X, C, S, Source>,
) -> Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]> {
    unit.begin(input)
        .fetch::<m![{ E } / ({ Symbol<Fetched<A, E>> })], m![{ E } % ({ Symbol<Fetched<A, E>> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::functional::normalization::tests::random;
    use crate::ops::method::{Direct, Sub};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Owner = 8, Pick = 8, Holder = 8, Key = 16, Chosen = 4];
    axes![Row = 64, Value = 128];
    const FLOOR: f32 = 1.5;
    const CHOSEN: [usize; Chosen::SIZE] = [63, 0, 17, 17];
    type Chip = m![1];
    type Table<D> = HbmTensor<D, Chip, m![Row, Value]>;
    type Whole<D, E> = DmTensor<D, Chip, m![1 # 2], m![1 # 256], E>;
    type Scores = DmTensor<f32, Chip, m![1 # 2], m![1 # 32, Holder], m![Owner, Pick, Key]>;
    type Peaks = DmTensor<f32, Chip, m![1 # 2], m![1 # 32, Owner], m![Pick]>;
    type Results = (
        Table<f32>,
        Table<f32>,
        Table<f32>,
        HbmTensor<f32, Chip, m![Row]>,
        HbmTensor<f32, Chip, m![Row]>,
        HbmTensor<bf16, Chip, m![Chosen, Value]>,
    );

    #[device(chip = 1)]
    fn primitives(
        device: &mut Device,
        left: &Table<bf16>,
        right: &Table<bf16>,
        offsets: &HbmTensor<i32, Chip, m![Chosen]>,
    ) -> Results {
        let a: Whole<bf16, m![Row, Value]> = left.to_dm(&mut device.tdma);
        let b: Whole<bf16, m![Row, Value]> = right.to_dm(&mut device.tdma);
        let mapped = Map::<_, Whole<f32, m![Row, Value]>, _>::new(sub(), |x| {
            x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 3.0)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0)
        })
        .forward(device, a.view());
        let first = b.view().tile::<m![Row], 1, m![Row = 1 # 64, Value]>(0);
        let held =
            Contramap::<VrfTensor<f32, Chip, m![1 # 2], m![1 # 256], m![Value]>, Direct<Sub>>::new(
            )
            .forward(device, first);
        let scaled = ZipWith::<_, Whole<f32, m![Row, Value]>, _>::new(main(), |x, held| {
            x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), held)
        })
        .forward(device, (a.view(), &held));
        let summed = ZipWith::<_, Whole<f32, m![Row, Value]>, _, Turns<m![Row, Value / 8]>>::new(
            main(),
            |pair, held| {
                pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), held, ())
                    .vector_fp_zip(FpBinaryOp::AddF)
            },
        )
        .forward(device, (a.view(), b.view(), &held));
        let means =
            Fold::<{ Monoid::Mean }, _, Whole<f32, m![Row]>, _, m![Value]>::new(main(), |x| {
                x.vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            })
            .forward(device, (a.view(), 0.5));

        // SAFETY: owners, picks, holders and keys name the rows and values in another order.
        let ordered = unsafe {
            mapped
                .view()
                .reshape::<Chip, m![1 # 2], m![1 # 256], m![Owner, Pick, Holder, Key]>()
        };
        let mut scores = Scores::new();
        ordered.to_dm_view(&mut device.tdma, scores.view_mut());
        let mut floor = Peaks::new();
        floor.view_mut().memset(FLOOR, &mut device.sub);
        let floor = Contramap::<
            VrfTensor<f32, Chip, m![1 # 2], m![1 # 32, Owner], m![Pick]>,
            Direct<Sub>,
        >::new()
        .forward(device, floor.view());
        let peaks =
            Fold::<{ Monoid::Max }, _, Peaks, _, Across<m![Owner], Key>>::new(main(), |x| {
                x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.5)
            })
            .forward(device, (scores.view(), &floor));
        let chosen = FlatMap::<DmTensor<bf16, Chip, m![1 # 2], m![Chosen # 256], m![Value]>>::new()
            .forward(device, (left, offsets));
        (
            mapped.to_hbm(&mut device.tdma),
            scaled.to_hbm(&mut device.tdma),
            summed.to_hbm(&mut device.tdma),
            means.to_hbm(&mut device.tdma),
            // SAFETY: an owner's picks are consecutive rows.
            unsafe { peaks.to_hbm::<m![Owner, Pick]>(&mut device.tdma).reshape() },
            chosen.to_hbm(&mut device.tdma),
        )
    }

    /// Every primitive computes, value by value, what its stage function and its fold say.
    #[tokio::test(flavor = "current_thread")]
    async fn primitives_compute_their_stage_functions() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(primitives.topology());
        let (left, right) = (random(64 * 128, 7), random(64 * 128, 11));
        let mut tables = Vec::new();
        for table in [&left, &right] {
            tables.push(
                HostTensor::<bf16, m![Row, Value]>::from_vec(table.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
        }
        let offsets = CHOSEN
            .map(|row| (row * 128 * size_of::<bf16>()) as i32)
            .to_vec();
        let offsets = HostTensor::<i32, m![Chosen]>::from_vec(offsets)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let results = launch(primitives, (&mut device, &tables[0], &tables[1], &offsets))
            .await
            .unwrap();
        let read = async |device: &mut Device, table: Table<f32>| {
            table
                .to_host::<m![Row, Value]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
        };
        let mapped = read(&mut device, results.0).await;
        let scaled = read(&mut device, results.1).await;
        let summed = read(&mut device, results.2).await;
        let means = results
            .3
            .to_host::<m![Row]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let peaks = results
            .4
            .to_host::<m![Row]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let chosen = results
            .5
            .to_host::<m![Chosen, Value]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let at = |table: &[bf16], row: usize, value: usize| table[row * 128 + value].to_f32();
        for row in 0..64 {
            let (mut squares, mut peak) = (0.0, FLOOR);
            for value in 0..128 {
                let (a, b) = (at(&left, row, value), at(&right, row, value));
                let held = at(&right, 0, value);
                let place = row * 128 + value;
                assert_eq!(
                    mapped[place],
                    a * 3.0 + 1.0,
                    "map, row {row}, value {value}"
                );
                assert_eq!(scaled[place], a * held, "held, row {row}, value {value}");
                assert_eq!(
                    summed[place],
                    a * held + b,
                    "turns, row {row}, value {value}"
                );
                squares += a * a;
                peak = (0.5 * mapped[place]).max(peak);
            }
            let mean = squares / 128.0 + 0.5;
            assert!((means[row] - mean).abs() < 1e-5, "mean of row {row}");
            assert_eq!(peaks[row], peak, "maximum of row {row}");
        }
        for (place, row) in CHOSEN.into_iter().enumerate() {
            for value in 0..128 {
                assert_eq!(
                    chosen[place * 128 + value].to_bits(),
                    left[row * 128 + value].to_bits(),
                    "chosen row {row}, value {value}"
                );
            }
        }
    }
}
