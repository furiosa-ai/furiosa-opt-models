//! The gated MLP with packed gate/up weights: `down(swiglu(gate_up(x)))`, its SwiGLU rounding
//! the SiLU of the gate to BF16 before the up half multiplies it.
//!
//! - Rows in HBM run the projections over rows and their SwiGLU in turn.
//! - A span's rows on chip run three stages its weight forms ([`spans`]) implement: the gate/up
//!   projections, the SwiGLU, and the down projection, which takes its product in two steps
//!   (staged, then projected). A schedule may land a tile's gate/up weights ahead of it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::functional::Begin;
use crate::functional::activation::SwiGlu;
use crate::functional::activation::elementwise::Flat;
use crate::functional::normalization::span::Owned;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;

mod rows;
pub mod spans;

/// Intermediate feature axis shared by dense feed-forward implementations.
#[derive(Clone, Debug)]
pub struct Intermediate<const N: usize, const PADDED: usize = N>;

impl<const N: usize, const PADDED: usize> AxisName for Intermediate<N, PADDED> {
    const NAME: Ident = Ident::new("Intermediate");
    const SIZE: usize = N;
}

/// The two weight matrices packed as gate followed by up.
#[derive(Debug, Clone)]
pub struct GateUp<I>(PhantomData<I>);

impl<I: AxisName> AxisName for GateUp<I> {
    const NAME: Ident = Ident::new("GateUp");
    const SIZE: usize = I::SIZE * 2;
}

/// Storage width of the down projection, including its kernel's zero padding.
#[derive(Debug, Clone)]
pub struct Down<I>(PhantomData<I>);

impl<const N: usize, const PADDED: usize> AxisName for Down<Intermediate<N, PADDED>> {
    const NAME: Ident = Intermediate::<N, PADDED>::NAME;
    const SIZE: usize = {
        assert!(PADDED >= N);
        PADDED
    };
}

/// A packed gate/up projection and a down projection, in a weight form each.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Mlp<Hidden: AxisName, Intermediate: AxisName, GateUpProjection, DownProjection>
where
    Down<Intermediate>: AxisName,
{
    pub gate_up: GateUpProjection,
    pub down: DownProjection,
    pub features: PhantomData<(Hidden, Intermediate)>,
}

impl<Hidden: AxisName, Intermediate: AxisName, GateUpProjection, DownProjection>
    Mlp<Hidden, Intermediate, GateUpProjection, DownProjection>
where
    Down<Intermediate>: AxisName,
{
    pub const fn new(gate_up: GateUpProjection, down: DownProjection) -> Self {
        Self {
            gate_up,
            down,
            features: PhantomData,
        }
    }

    /// The gate/up and down projections [`Self::new`] took.
    pub fn into_parts(self) -> (GateUpProjection, DownProjection) {
        (self.gate_up, self.down)
    }

    /// The gate/up and down projections, borrowed.
    pub fn parts(&self) -> (&GateUpProjection, &DownProjection) {
        (&self.gate_up, &self.down)
    }
}

// Gate then up in the packed projection.
axes![Term = 2];

/// Rows in HBM: the gate/up projection, its SwiGLU and the down projection, each over rows.
impl<'x, H: AxisName, I: AxisName, R: AxisName, X: M, F, D, Y, Z, O>
    Module<&'x HbmTensor<bf16, X, m![R, H]>> for Mlp<H, I, F, D>
where
    Down<I>: AxisName,
    F: Module<&'x HbmTensor<bf16, X, m![R, H]>, Output = Y>,
    SwiGlu: for<'a> Module<&'a Y, Output = Z>,
    D: for<'a> Module<&'a Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x HbmTensor<bf16, X, m![R, H]>) -> O {
        let projected = self.gate_up.forward(&mut *device, input);
        let product = Module::forward(&SwiGlu, &mut *device, &projected);
        self.down.forward(device, &product)
    }
}

/// A span's rows on chip: the three stages, one after another.
impl<'x, H, I, Rows, Capacity, F, D, A, B, G, P, C> Module<&'x Live<Owned<H, Rows>, Capacity>>
    for Mlp<H, I, F, D>
where
    H: AxisName,
    I: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    Down<I>: AxisName,
    F: Module<Begin<()>, Output = A>,
    F: Module<Begin<(A, Live<&'x Owned<H, Rows>, Capacity>)>, Output = B>,
    F: for<'s> Module<((B, Live<&'x Owned<H, Rows>, Capacity>), &'s mut ()), Output = G>,
    SwiGlu: Module<Live<G, Capacity>, Output = P>,
    D: Module<Begin<Live<P, Capacity>>, Output = C>,
    D: for<'s> Module<(Live<C, Capacity>, &'s mut ()), Output = Owned<H, Rows>>,
{
    type Output = Live<Owned<H, Rows>, Capacity>;

    fn forward(
        &self,
        device: &mut Device,
        normalized: &'x Live<Owned<H, Rows>, Capacity>,
    ) -> Self::Output {
        let (tile, rows) = (normalized.with(()), normalized.with(normalized.value()));
        let weights = self.gate_up.forward(&mut *device, Begin(()));
        let begun = self.gate_up.forward(&mut *device, Begin((weights, rows)));
        let projected = self.gate_up.forward(&mut *device, ((begun, rows), &mut ()));
        let product = Module::forward(&SwiGlu, &mut *device, tile.with(projected));
        let staged = self.down.forward(&mut *device, Begin(tile.with(product)));
        tile.with(self.down.forward(device, (tile.with(staged), &mut ())))
    }
}

/// Rows in HBM, a tile of rows at a time; as for rows on chip, the SiLU of the gate rounds to
/// BF16 before it multiplies the up half.
impl<'x, I: AxisName, R: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>> for SwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
    ) -> HbmTensor<bf16, Chips, m![R, I]> {
        let mut output = HbmTensor::new();
        Module::forward(&SwiGlu, device, (input, &mut output));
        output
    }
}

#[derive(Clone, Debug)]
struct SwiGluVrf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SwiGluVrf<E> {
    const NAME: Ident = Ident::new("SwiGluVrf");
    const SIZE: usize = {
        let mut step = E::SIZE;
        while step > 1536 || !E::SIZE.is_multiple_of(step) || !step.is_multiple_of(8) {
            if step <= 8 {
                break;
            }
            step -= 8;
        }
        step
    };
}

/// Elements a pass that zips two sources takes of one before the other: a pass that changes source
/// at every packet runs at a third of its rate.
#[derive(Clone, Debug)]
struct Run<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for Run<E> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = if E::SIZE.is_multiple_of(64) { 64 } else { 8 };
}

impl<
    'a,
    'b,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for SwiGlu
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, gate, up)
    }
}

pub(crate) fn silu_dm<O: AxisName, Chips: M, Cluster: M, Slice: M, E: M, Time: M>(
    device: &mut Device,
    gate: &DmTensor<bf16, Chips, Cluster, Slice, E>,
) -> DmTensor<bf16, Chips, Cluster, Slice, E> {
    map(
        device,
        Map::<DmTensor<bf16, Chips, Cluster, Slice, E>, Packets<Time, m![O % 8]>>::on(|x| {
            x.narrow().stash().sigmoid().mul(Stash).widen()
        }),
        gate.view(),
    )
}

pub(crate) fn product_dm<O: AxisName, Chips: M, Cluster: M, Slice: M, E: M, Time: M, Narrow: M>(
    device: &mut Device,
    (gate, up): (
        &DmTensor<bf16, Chips, Cluster, Slice, E>,
        &DmTensor<bf16, Chips, Cluster, Slice, E>,
    ),
    output: &mut DmTensor<bf16, Chips, Cluster, Slice, E>,
) {
    let active = silu_dm::<O, Chips, Cluster, Slice, E, Time>(device, gate);
    let up = contramap::<
        VrfTensor<f32, Chips, Cluster, Slice, E>,
        { Transport::Direct(Tu::Sub) },
        Packets<Time, m![O % 8]>,
        _,
    >(&mut *device, up.view());
    map(
        device,
        Map::<DmTensor<bf16, Chips, Cluster, Slice, E>, Packets<Time, m![O % 8]>>::on(|x| {
            x.narrow().mul(&up).widen()
        }),
        (active.view(), output.view_mut()),
    );
}

/// `silu(gate) * up` on `UNIT`, in FP32 and rounded once.
pub(crate) fn swiglu<
    const UNIT: Tu,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
>(
    device: &mut Device,
    gate: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    up: &DmTensor<D, Chips, Cluster, Slice, Elem>,
) -> DmTensor<D, Chips, Cluster, Slice, Elem>
where
    Device: AsMut<TuContext<UNIT>>,
{
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "SwiGlu requires a positive multiple of 8 elements per slice"
        );
    }
    type Step<E> = Symbol<SwiGluVrf<E>>;
    type Chunks<E> = m![{ Symbol<Flat<E>> } / ({ Step<E> })];
    type Chunk<E> = m![{ Symbol<Flat<E>> } % ({ Step<E> })];

    if const {
        SwiGluVrf::<Elem>::SIZE <= 1536
            && Elem::SIZE.is_multiple_of(SwiGluVrf::<Elem>::SIZE)
            && SwiGluVrf::<Elem>::SIZE.is_multiple_of(8)
            && Elem::SIZE / SwiGluVrf::<Elem>::SIZE <= if matches!(UNIT, Tu::Sub) { 8 } else { 4 }
    } {
        // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
        let gate = unsafe {
            gate.view()
                .reshape::<Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]>()
        };
        let up = unsafe {
            up.view()
                .reshape::<Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]>()
        };
        let mut out: DmTensor<D, Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]> =
            DmTensor::new();
        #[unroll]
        for c in 0..const { Elem::SIZE / SwiGluVrf::<Elem>::SIZE } {
            let up_c = up
                .clone()
                .tile::<Chunks<Elem>, 1, m![{ Chunks<Elem> } = 1 # ({ Chunks<Elem> }), { Chunk<Elem> }]>(c)
                .unpad::<m![{ Chunk<Elem> }]>();
            let gate_c = gate
                .clone()
                .tile::<Chunks<Elem>, 1, m![{ Chunks<Elem> } = 1 # ({ Chunks<Elem> }), { Chunk<Elem> }]>(c)
                .unpad::<m![{ Chunk<Elem> }]>();
            type Eights<E> = Packets<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>;
            let up = contramap::<
                VrfTensor<f32, Chips, Cluster, Slice, m![{ Chunk<Elem> }]>,
                { Transport::Direct(Tu::Sub) },
                Eights<Elem>,
                _,
            >(&mut *device, up_c);
            type Place<E> = m![{ Chunks<E> } = 1 #{!} ({ Chunks<E> }), { Chunk<E> }];
            map(
                &mut *device,
                Map::<DmTensor<D, Chips, Cluster, Slice, Place<Elem>>, Eights<Elem>, UNIT>::on(
                    |x| x.narrow().stash().sigmoid().mul(Stash).mul1(&up).widen(),
                ),
                (
                    gate_c,
                    out.view_mut().tile::<Chunks<Elem>, 1, Place<Elem>>(c),
                ),
            );
        }
        // SAFETY: inverse of the local flattening above.
        return unsafe { out.reshape() };
    }
    swiglu_stream::<UNIT, D, _, _, _, _>(device, gate, up)
}

fn swiglu_stream<
    const T: Tu,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
>(
    device: &mut Device,
    gate: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    up: &DmTensor<D, Chips, Cluster, Slice, Elem>,
) -> DmTensor<D, Chips, Cluster, Slice, Elem>
where
    Device: AsMut<TuContext<T>>,
{
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "SwiGlu requires a positive multiple of 8 elements per slice"
        );
    }
    type Elements<E> = m![{ Symbol<Flat<E>> }];
    type Runs<E> = m![{ Elements<E> } / ({ Symbol<Run<E>> })];
    // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
    let gate = unsafe {
        gate.view()
            .reshape::<Chips, Cluster, Slice, Elements<Elem>>()
    };
    let up = unsafe { up.view().reshape::<Chips, Cluster, Slice, Elements<Elem>>() };
    type Values<D, Chips, Cluster, Slice, E> = DmTensor<D, Chips, Cluster, Slice, Elements<E>>;
    let activated = map(
        &mut *device,
        Map::<
            Values<D, Chips, Cluster, Slice, Elem>,
            Packets<m![{ Elements<Elem> } / 8], m![{ Elements<Elem> } % 8]>,
            T,
        >::on(|x| x.narrow().stash().sigmoid().mul(Stash).widen()),
        gate,
    );
    let product = zip_with(
        device,
        ZipWith::<
            Values<D, Chips, Cluster, Slice, Elem>,
            Interleave<Runs<Elem>, m![{ Elements<Elem> } % ({ Symbol<Run<Elem>> }) / 8]>,
            T,
        >::on(|pair, ()| pair.zip_mul()),
        (activated.view(), up, ()),
    );
    // SAFETY: inverse of the local flattening above.
    unsafe { product.reshape() }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::Module;
    use furiosa_opt_std::runtime::launch;

    use super::*;
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::linear::Linear;
    use crate::functional::normalization;
    use crate::tensor::Chip;
    use crate::tensor::Parameter;
    use crate::tensor::live::Rows;
    use crate::tests::DEVICE;

    struct Fixture;

    type RowsMlp<H, I> = Mlp<H, I, Linear<H, GateUp<I>>, Linear<I, H>>;

    impl Fixture {
        fn silu(x: f64) -> f64 {
            x / (1.0 + (-x).exp())
        }

        fn rounded(x: f64) -> f64 {
            f64::from(bf16::from_f32(x as f32).to_f32())
        }
    }

    /// `R` gate/up rows in HBM, every `stride`-th row checked against the reference with the SiLU
    /// rounded to BF16 first.
    impl Fixture {
        async fn gated_rows_match<R: AxisName>(stride: usize) {
            let _lease = DEVICE.lock().await;
            type I = Intermediate<14336>;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let width = I::SIZE;
            let packed: Vec<bf16> =
                normalization::tests::random(R::SIZE * 2 * width, 0x2545_f491_4f6c_dd1d)
                    .iter()
                    .map(|v| bf16::from_f32(v.to_f32() * 6.0))
                    .collect();
            let input = HostTensor::<bf16, m![R, { Symbol<GateUp<I>> }]>::from_vec(packed.clone())
                .to_hbm::<Chip, m![R, { Symbol<GateUp<I>> }]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(gated_rows, (&mut device, &input))
                .await
                .unwrap()
                .to_host::<m![R, I]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (row, column) = (index / width, index % width);
                if row % stride != 0 {
                    continue;
                }
                let gate = f64::from(packed[row * 2 * width + column].to_f32());
                let up = f64::from(packed[row * 2 * width + width + column].to_f32());
                let expected = Self::rounded(Self::silu(gate)) * up;
                let got = f64::from(got.to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 128.0 + 1e-3,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }
    /// The MLP over `R` rows in HBM: `checked` rows match the reference with BF16 gate, up, SiLU
    /// and product, within 2 % of each row's RMS.
    impl Fixture {
        async fn rows_mlp_matches<R: AxisName>(checked: &[usize]) {
            let _lease = DEVICE.lock().await;
            type H = Hidden<5376>;
            type I = Intermediate<14336>;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let random = normalization::tests::random;
            let (hidden, width) = (H::SIZE, I::SIZE);
            let inputs = random(R::SIZE * hidden, 0x2545_f491_4f6c_dd1d);
            let up_weight = random(2 * width * hidden, 0x9e37_79b9_7f4a_7c15);
            let down_weight = random(hidden * width, 0x0123_4567_89ab_cdef);
            let widened = |values: &[bf16]| values.iter().map(|v| v.to_f32()).collect::<Vec<f32>>();
            let (x, w1, w2) = (widened(&inputs), widened(&up_weight), widened(&down_weight));
            let up: Linear<H, GateUp<I>> = Linear::new(Parameter::new(
                HostTensor::<bf16, m![{ Symbol<GateUp<I>> }, H]>::from_vec(up_weight)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let down: Linear<I, H> = Linear::new(Parameter::new(
                HostTensor::<bf16, m![H, I]>::from_vec(down_weight)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let mlp: RowsMlp<H, I> = Mlp::new(up, down);
            let input = HostTensor::<bf16, m![R, H]>::from_vec(inputs)
                .to_hbm::<Chip, m![R, H]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(mlp_rows, (&mut device, &mlp, &input))
                .await
                .unwrap()
                .to_host::<m![R, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            };
            for &row in checked {
                let x = &x[row * hidden..][..hidden];
                let product: Vec<f32> = (0..width)
                    .map(|j| {
                        let gate = Self::rounded(dot(x, &w1[j * hidden..][..hidden]));
                        let up = Self::rounded(dot(x, &w1[(width + j) * hidden..][..hidden]));
                        Self::rounded(Self::rounded(Self::silu(gate)) * up) as f32
                    })
                    .collect();
                let expected: Vec<f64> = (0..hidden)
                    .map(|o| dot(&product, &w2[o * width..][..width]))
                    .collect();
                let rms = (expected.iter().map(|e| e * e).sum::<f64>() / hidden as f64).sqrt();
                for (column, expected) in expected.iter().enumerate() {
                    let got = f64::from(output[row * hidden + column].to_f32());
                    assert!(
                        (got - expected).abs() <= 0.02 * rms,
                        "row {row} column {column}: {got} vs {expected} (row rms {rms})"
                    );
                }
            }
        }
    }

    /// The MLP over `R` rows in HBM with the gated MLP oracle's sparse weights: every row matches
    /// the oracle within 3 % and one BF16 ulp of every summed term.
    impl Fixture {
        async fn oracle_matches<H: AxisName, I: AxisName, R: AxisName>()
        where
            Down<I>: AxisName,
        {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let [gate, up, down] = weights(H::SIZE, I::SIZE);
            let up =
                HostTensor::<bf16, m![{ Symbol<GateUp<I>> }, H]>::from_vec([gate, up].concat())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let down = HostTensor::<bf16, m![H, I]>::from_vec(down)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mlp: RowsMlp<H, I> = Mlp::new(
                Linear::new(Parameter::new(up)),
                Linear::new(Parameter::new(down)),
            );
            let inputs = inputs(R::SIZE, H::SIZE);
            let expected = oracle(&inputs, H::SIZE, I::SIZE);
            let input = HostTensor::<bf16, m![R, H]>::from_vec(inputs)
                .to_hbm::<Chip, m![R, H]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(mlp_rows, (&mut device, &mlp, &input))
                .await
                .unwrap()
                .to_host::<m![R, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, (got, &(expected, ulps))) in output.iter().zip(&expected).enumerate() {
                let got = got.to_f32();
                assert!(
                    (got - expected).abs() <= 0.03 * expected.abs().max(1.0) + ulps,
                    "row {} column {}: {got} vs {expected}",
                    index / H::SIZE,
                    index % H::SIZE
                );
            }
        }
    }

    /// Each down row reads one channel in each of this many equal ranges of the intermediate width.
    const PARTS: usize = 8;

    fn coefficient(term: usize, row: usize, column: usize) -> bf16 {
        bf16::from_f32(((row * 31 + column * 13 + term * 47) % 37) as f32 / 16.0 - 1.125)
    }

    /// The hidden columns every gate and up row reads.
    fn columns(hidden: usize) -> [usize; 6] {
        [
            0,
            129,
            hidden / 4 - 1,
            hidden / 2,
            3 * hidden / 4 + 1,
            hidden - 1,
        ]
    }

    fn channel(intermediate: usize, row: usize, part: usize) -> usize {
        let range = intermediate / PARTS;
        part * range + (row * 17 + part * 131) % range
    }

    pub(crate) fn inputs(rows: usize, hidden: usize) -> Vec<bf16> {
        (0..rows)
            .flat_map(|row| {
                (0..hidden).map(move |column| {
                    bf16::from_f32(
                        ((row * 19 + column * 29 + row * column % 17) % 113) as f32 / 64.0 - 0.875,
                    )
                })
            })
            .collect()
    }

    /// `down(silu(gate x) * up x)` of every row: the gate, up, SiLU and product each round to
    /// BF16 and the down projection sums in FP32, within one BF16 ulp of every summed term.
    pub(crate) fn oracle(inputs: &[bf16], hidden: usize, intermediate: usize) -> Vec<(f32, f32)> {
        let rounded = |value: f32| bf16::from_f32(value).to_f32();
        inputs
            .chunks_exact(hidden)
            .flat_map(|row| {
                let activated = move |channel: usize| {
                    let term = |term: usize| {
                        columns(hidden)
                            .iter()
                            .enumerate()
                            .map(|(index, &column)| {
                                row[column].to_f32() * coefficient(term, channel, index).to_f32()
                            })
                            .sum::<f32>()
                    };
                    let gate = rounded(term(0));
                    rounded(rounded(gate / (1.0 + (-gate).exp())) * rounded(term(1)))
                };
                (0..hidden).map(move |output| {
                    (0..PARTS)
                        .map(|part| {
                            let term = activated(channel(intermediate, output, part))
                                * coefficient(2, output, part).to_f32();
                            (term, term.abs() / 128.0)
                        })
                        .fold((0.0, 0.0), |(sum, ulps), (term, ulp)| {
                            (sum + term, ulps + ulp)
                        })
                })
            })
            .collect()
    }

    /// The gate, up and down coefficients `oracle` reads, every other coefficient zero.
    pub(crate) fn weights(hidden: usize, intermediate: usize) -> [Vec<bf16>; 3] {
        let [mut gate, mut up] = [0, 1].map(|_| vec![bf16::from_f32(0.0); intermediate * hidden]);
        for channel in 0..intermediate {
            for (index, column) in columns(hidden).into_iter().enumerate() {
                gate[channel * hidden + column] = coefficient(0, channel, index);
                up[channel * hidden + column] = coefficient(1, channel, index);
            }
        }
        let mut down = vec![bf16::from_f32(0.0); hidden * intermediate];
        for row in 0..hidden {
            for part in 0..PARTS {
                down[row * intermediate + channel(intermediate, row, part)] =
                    coefficient(2, row, part);
            }
        }
        [gate, up, down]
    }

    #[device(chip = 1)]
    fn gated_rows<I: AxisName, R: AxisName>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, { Symbol<GateUp<I>> }]>,
    ) -> HbmTensor<bf16, Chip, m![R, I]> {
        Module::forward(&SwiGlu, device, input)
    }
    #[device(chip = 1)]
    fn mlp_rows<H: AxisName, I: AxisName, R: AxisName>(
        device: &mut Device,
        mlp: &RowsMlp<H, I>,
        input: &HbmTensor<bf16, Chip, m![R, H]>,
    ) -> HbmTensor<bf16, Chip, m![R, H]>
    where
        Down<I>: AxisName,
    {
        mlp.forward(device, input)
    }
    /// Rows in HBM take `bf16(bf16(silu(gate)) * up)` of their two halves, the SiLU rounded first.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_in_hbm_round_the_silu_first() {
        Fixture::gated_rows_match::<Rows<128>>(1).await;
    }
    /// Four rows at the ends of the first two tiles through the whole MLP.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_mlp_matches_the_reference() {
        Fixture::rows_mlp_matches::<Rows<128>>(&[0, 63, 64, 127]).await;
    }

    /// Each decoder width's MLP over rows matches the gated MLP's oracle.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_mlp_matches_the_oracle_at_every_width() {
        Fixture::oracle_matches::<Hidden<1024>, Intermediate<3072>, Rows<128>>().await;
        Fixture::oracle_matches::<Hidden<2048>, Intermediate<6144>, Rows<128>>().await;
        Fixture::oracle_matches::<Hidden<2560>, Intermediate<9728>, Rows<128>>().await;
        Fixture::oracle_matches::<Hidden<4096>, Intermediate<12288>, Rows<128>>().await;
        Fixture::oracle_matches::<Hidden<4096>, Intermediate<14336>, Rows<128>>().await;
        Fixture::oracle_matches::<Hidden<5120>, Intermediate<25600>, Rows<128>>().await;
    }
}
