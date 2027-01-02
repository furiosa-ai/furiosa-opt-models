//! What a recurrence's norms, products, filter and weighted sums compute, value by value, through
//! the public API.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::models::decoder::qwen3_5::{
    causal::Causal,
    recurrent::{GatedDelta, outer::OuterProduct},
    weighted::WeightedSum,
};
use furiosa_opt_kernels::primitives::order::Packets;
use furiosa_opt_kernels::primitives::{Transport, contramap};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

axes![Row = 8, Eight = 8, Elem = 64, Pick = 4, Tap = 4, Part = 8];

type Chip = m![1];
type Clusters = m![1 # 2];
type One = m![1 # 256];
type OnChip<D, E> = HbmTensor<D, Chip, E>;
type Dm<D, E, S = One> = DmTensor<D, Chip, Clusters, S, E>;
type Vrf<D, E, S = One> = VrfTensor<D, Chip, Clusters, S, E>;

/// Values from -1 to 1, on a grid that FP32 products of two hold exactly.
fn values(count: usize, seed: usize) -> Vec<bf16> {
    (0..count)
        .map(|at| bf16::from_f32(((at * 37 + seed * 101) % 129) as f32 / 64.0 - 1.0))
        .collect()
}

fn floats(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

async fn store<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> OnChip<D, E> {
    HostTensor::<D, E>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    tensor: OnChip<D, E>,
) -> Vec<D> {
    tensor
        .to_host::<E>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
}

/// `values` in registers, eight a packet.
fn registers<D: VeScalar, S: M, E: M>(device: &mut Device, values: &Dm<D, E, S>) -> Vrf<D, E, S> {
    contramap::<
        Vrf<D, E, S>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ E } / 8], m![{ E } % 8]>,
        _,
    >(device, values.view())
}

type Combined = (
    OnChip<f32, m![Elem]>,
    OnChip<f32, m![Elem]>,
    OnChip<f32, m![1, 1, Row, Elem]>,
    OnChip<bf16, m![Elem]>,
    OnChip<bf16, m![Elem]>,
    OnChip<f32, Pair<m![Pick], m![Elem]>>,
);

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
fn combine(
    device: &mut Device,
    x: &OnChip<bf16, m![Elem]>,
    y: &OnChip<f32, m![Elem]>,
    rows: &OnChip<bf16, m![Pick, Elem]>,
    window: &OnChip<bf16, m![Tap, Elem]>,
    lone: &OnChip<f32, m![Pick, Eight]>,
    column: &OnChip<f32, m![Row, Eight]>,
    taps: &OnChip<f32, m![Elem / 8, Tap, Elem % 8]>,
    parts: &OnChip<bf16, m![Part, Pick, Elem]>,
    shares: &OnChip<f32, m![Part, Pick, Eight]>,
) -> Combined {
    let x: Dm<bf16, m![Elem]> = x.to_dm(&mut device.tdma);
    let y: Dm<f32, m![Elem]> = y.to_dm(&mut device.tdma);
    let rows: Dm<bf16, m![Pick, Elem]> = rows.to_dm(&mut device.tdma);
    let window: Dm<bf16, m![Tap, Elem]> = window.to_dm(&mut device.tdma);
    let lone: Dm<f32, m![Pick, Eight]> = lone.to_dm(&mut device.tdma);
    let column: Dm<f32, m![Row, Eight]> = column.to_dm(&mut device.tdma);
    let taps: Dm<f32, m![Elem / 8, Tap, Elem % 8]> = taps.to_dm(&mut device.tdma);
    let held = registers(device, &y);
    // SAFETY: the first of eight equal values stands for them.
    let lone: Vrf<f32, m![Pick, 1 # 8]> = unsafe { registers(device, &lone).reshape() };
    // SAFETY: as above.
    let column: Vrf<f32, m![1, 1, Row, 1 # 8]> = unsafe { registers(device, &column).reshape() };
    let taps = registers(device, &taps);
    let normed: Dm<f32, m![Elem]> =
        GatedDelta::gated_norm::<false, _, _, _, _, _, _, _, _, _>(device, &x, &x, &held, &held);
    let added: Dm<f32, m![Elem]> = OuterProduct::add_loaded(device, &y, &x, &held);
    // SAFETY: a unit axis in front changes no element's place.
    let key: Dm<bf16, m![1, Elem]> = unsafe { x.reshape() };
    let product =
        OuterProduct::outer::<_, _, _, m![1], m![1], m![Row], m![Elem], _>(device, &key, &column);
    let filtered = Causal::convolve_one::<Tap, _, _, _, m![Elem]>(device, &window, &taps);
    let chosen = WeightedSum::sum_choices::<Pick, _, _, _, m![Elem]>(device, &rows, &lone, &held);
    let parts: Dm<bf16, Pair<m![Pick], m![Elem]>, m![1 # 32, Part]> = parts.to_dm(&mut device.tdma);
    let shares: Dm<f32, m![Pick, Eight], m![1 # 32, Part]> = shares.to_dm(&mut device.tdma);
    // SAFETY: the first of eight equal values stands for them.
    let shares: Vrf<f32, Pair<m![Pick], m![1 # 8]>, m![1 # 32, Part]> =
        unsafe { registers(device, &shares).reshape() };
    let merged: Dm<f32, Pair<m![Pick], m![Elem]>, m![1 # 32, 1 # 8]> =
        WeightedSum::sum_slices::<Part, _, _, _, _, _, _, _, _>(device, &parts, &shares);
    (
        normed.to_hbm(&mut device.tdma),
        added.to_hbm(&mut device.tdma),
        product.to_hbm(&mut device.tdma),
        filtered.to_hbm(&mut device.tdma),
        chosen.to_hbm(&mut device.tdma),
        merged.to_hbm(&mut device.tdma),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn combines_rows_by_their_weights() {
    let mut device = open(combine.topology());
    let (x, y) = (values(64, 3), floats(&values(64, 5)));
    let (rows, lone) = (values(4 * 64, 7), floats(&values(4, 9)));
    let (column, taps) = (floats(&values(8, 11)), floats(&values(4 * 64, 13)));
    let shares = floats(&values(8 * 4, 17));
    let mut parts = values(8 * 4 * 64, 19);
    // An element that is not finite counts as zero.
    parts[70] = bf16::from_f32(f32::NAN);
    let eight = |values: &[f32]| values.iter().flat_map(|&v| [v; 8]).collect::<Vec<f32>>();
    let a = store(&mut device, x.clone()).await;
    let b = store(&mut device, y.clone()).await;
    let r = store(&mut device, rows.clone()).await;
    let n = store(&mut device, rows.clone()).await;
    let l = store(&mut device, eight(&lone)).await;
    let c = store(&mut device, eight(&column)).await;
    let t = store(&mut device, taps.clone()).await;
    let p = store(&mut device, parts.clone()).await;
    let s = store(&mut device, eight(&shares)).await;
    let args = (&mut device, &a, &b, &r, &n, &l, &c, &t, &p, &s);
    let out = launch(combine, args).await.unwrap();
    let normed = load(&mut device, out.0).await;
    let added = load(&mut device, out.1).await;
    let product = load(&mut device, out.2).await;
    let filtered = load(&mut device, out.3).await;
    let chosen = load(&mut device, out.4).await;
    let merged = load(&mut device, out.5).await;
    for at in 0..64 {
        let key = x[at].to_f32();
        let want = key * y[at] * y[at] / (1.0 + (-key).exp());
        assert!(
            (normed[at] - want).abs() <= 1e-4 * want.abs().max(1e-2),
            "norm {at}: {} for {want}",
            normed[at]
        );
        assert_eq!(added[at], y[at] + key * y[at], "added {at}");
        for row in 0..8 {
            assert_eq!(
                product[row * 64 + at],
                key * column[row],
                "outer [{row}, {at}]"
            );
        }
        let row = |row: usize| rows[row * 64 + at].to_f32();
        let want: f32 = (0..4)
            .map(|tap| row(tap) * taps[(at / 8 * 4 + tap) * 8 + at % 8])
            .sum();
        assert_eq!(filtered[at], bf16::from_f32(want), "filtered {at}");
        let want: f32 = (0..4).map(|pick| row(pick) * lone[pick]).sum();
        assert_eq!(chosen[at], bf16::from_f32(want + y[at]), "chosen {at}");
        for pick in 0..4 {
            let part = |part: usize| parts[(part * 4 + pick) * 64 + at].to_f32();
            let want: f32 = (0..8)
                .filter(|&at| part(at).is_finite())
                .map(|at| part(at) * shares[at * 4 + pick])
                .sum();
            assert_eq!(merged[pick * 64 + at], want, "merged [{pick}, {at}]");
        }
    }
}
