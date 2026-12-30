//! The dense forms of the span MLP's weights, BF16 coefficients or E4M3 codes the contraction
//! restores by their rows' scales: the packed gate/up and the down projections run on a span's live
//! rows a band at a time, through HBM, where their SwiGLU runs over rows.

use crate::Module;
use crate::functional::activation::SwiGlu;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::linear::Matrix;
use crate::functional::normalization::span::{Fill, Owned};
use crate::functional::{Begin, normalization};
use crate::modules::linear::{Affine, Linear};
use crate::modules::lora;
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// A span's rows in HBM, row by row, as the SwiGLU over rows and the projections write them.
type Lines<Rows, Width> = HbmTensor<bf16, Chip, m![Rows, Width]>;

/// A span's rows in HBM as its slices hold them, sixteen features a block, in groups of eight rows.
type Grouped<Rows, Width> = HbmTensor<
    bf16,
    Chip,
    m![Rows / 8, { normalization::Part<Width> }, Rows % 8, { normalization::Offset<Width> }],
>;

/// The packed gate/up weights need nothing landed before a span's rows arrive.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<()>>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<()>) {}
}

/// Nor anything before the projection's last step, which projects the rows alone.
impl<'t, Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>) {}
}

/// The packed gate/up projection of a span's live rows, which move to HBM for it.
impl<'t, 'x, Hidden, Intermediate, Rows, Capacity, T>
    Module<(((), Live<&'t Owned<Hidden, Rows>, Capacity>), &'x mut ())>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = Lines<Rows, GateUp<Intermediate>>;

    fn forward(
        &self,
        context: &mut Device,
        (((), normalized), ()): (((), Live<&'t Owned<Hidden, Rows>, Capacity>), &'x mut ()),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (normalized.value().view(), grouped.view_mut()),
        );
        let mut lines = Lines::new();
        self.affine.forward(
            &mut *context,
            (
                Live::all().subrange(0, normalized.rows()),
                &grouped,
                &mut lines,
            ),
        );
        lines
    }
}

/// The packed gate/up projection of a span's live rows plus each adapter's update of them.
impl<'s, 'a, 't, Hidden, Intermediate, Rows, Capacity, A, B, K, const N: usize>
    Module<(
        ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    )> for Linear<Hidden, GateUp<Intermediate>, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> Module<
            (
                Live<(), Rows>,
                &'i Grouped<Rows, Hidden>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> Module<
            (
                Live<(), Rows>,
                &'r HbmTensor<bf16, Chip, m![Rows, K]>,
                &'o mut Lines<Rows, GateUp<Intermediate>>,
            ),
            Output = (),
        >,
{
    type Output = Lines<Rows, GateUp<Intermediate>>;

    fn forward(
        &self,
        context: &mut Device,
        (((), normalized), adapters): (
            ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
            &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
        ),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (normalized.value().view(), grouped.view_mut()),
        );
        let live = Live::all().subrange(0, normalized.rows());
        let mut lines = Lines::new();
        self.affine
            .forward(&mut *context, (live, &grouped, &mut lines));
        adapters.add(context, live, &grouped, normalized.start(), lines)
    }
}

/// `bf16(bf16(silu(gate)) * up)` of a span's live gate/up rows in HBM, a tile of them at a time;
/// the rows of the tiles past them are unspecified.
impl<Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Module<Live<Lines<Rows, GateUp<Intermediate>>, Capacity>> for SwiGlu
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        context: &mut Device,
        projected: Live<Lines<Rows, GateUp<Intermediate>>, Capacity>,
    ) -> Self::Output {
        let mut product = Lines::new();
        let live = projected.with(());
        Module::forward(self, context, (projected.value(), &mut product, live));
        product
    }
}

/// The product, already in HBM, waits there for the down projection.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<Live<Lines<Rows, Intermediate>, Capacity>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(product): Begin<Live<Lines<Rows, Intermediate>, Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// The dense down projection lands no weight panel ahead of its product: the contraction reads its
/// slabs from HBM.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<usize>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<usize>) {}
}

/// Nor a place for its first panel before any product arrives.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<Begin<()>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<Begin<()>>) {}
}

/// Nor anything into that place.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<&mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: &mut ()) {}
}

/// The product waits in HBM for the down projection whatever its first panel's place holds.
impl<'f, Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(product): Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value().0
    }
}

/// The product, already in HBM, waits there for the down projection, no panel landed for it.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin((product, ())): Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// Nor does any of its input land before it projects: the product is the down projection's input.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Live<(Lines<Rows, Intermediate>, ()), Capacity>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        staged: Live<(Lines<Rows, Intermediate>, ()), Capacity>,
    ) -> Lines<Rows, Intermediate> {
        staged.into_value().0
    }
}

/// Nor a weight panel after it.
impl<Hidden, Intermediate, Rows, T> Module<(Lines<Rows, Intermediate>, ())>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        (product, ()): (Lines<Rows, Intermediate>, ()),
    ) -> Lines<Rows, Intermediate> {
        product
    }
}

/// The down projection of a span's live product rows plus each adapter's update of them, landed
/// back on chip as the span's rows.
impl<'s, 'a, Hidden, Intermediate, Rows, Capacity, A, B, K, const N: usize>
    Module<(
        Live<Lines<Rows, Intermediate>, Capacity>,
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    )> for Linear<Intermediate, Hidden, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> Module<
            (
                Live<(), Rows>,
                &'i Lines<Rows, Intermediate>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> Module<
            (
                Live<(), Rows>,
                &'r HbmTensor<bf16, Chip, m![Rows, K]>,
                &'o mut Lines<Rows, Hidden>,
            ),
            Output = (),
        >,
{
    type Output = Owned<Hidden, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        (product, adapters): (
            Live<Lines<Rows, Intermediate>, Capacity>,
            &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
        ),
    ) -> Owned<Hidden, Rows> {
        let live = Live::all().subrange(0, product.rows());
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine
            .forward(&mut *context, (live, product.value(), &mut projected));
        let projected = adapters.add(context, live, product.value(), product.start(), projected);
        contramap::<Owned<Hidden, Rows>, { Transport::Tdma }, (), _>(context, &projected)
    }
}

/// The down projection of a span's live product rows, landed back on chip as the span's rows.
impl<'x, Hidden, Intermediate, Rows, Capacity, T>
    Module<(Live<Lines<Rows, Intermediate>, Capacity>, &'x mut ())>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
    Fill: for<'p> Module<(&'p Lines<Rows, Hidden>, Live<(), Rows>), Output = Owned<Hidden, Rows>>,
{
    type Output = Owned<Hidden, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        (product, ()): (Live<Lines<Rows, Intermediate>, Capacity>, &'x mut ()),
    ) -> Owned<Hidden, Rows> {
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine.forward(
            &mut *context,
            (
                Live::all().subrange(0, product.rows()),
                product.value(),
                &mut projected,
            ),
        );
        Fill.forward(
            context,
            (&projected, Live::all().subrange(0, product.rows())),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::functional::Begin;
    use crate::functional::activation::SwiGlu;
    use crate::functional::activation::swiglu::{GateUp, Intermediate};
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::normalization::Blocked;
    use crate::functional::normalization::span::{Fill, Owned, Span, Spill};
    use crate::functional::normalization::tests::random;
    use crate::modules::feedforward::Mlp;
    use crate::modules::linear::Linear;
    use crate::tensor::live::Live;
    use crate::tensor::live::tests::count;
    use crate::tensor::scalar::Value;
    use crate::tensor::{Chip, Parameter};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    type Rows<H> = HbmTensor<bf16, Chip, Blocked<H, Span>>;
    type Tile<H> = Live<Owned<H, Span>, Span>;
    type Linears<H, I> = Mlp<Linear<H, GateUp<I>, Chip>, SwiGlu, Linear<I, H, Chip>>;

    const SEEDS: (u64, u64, u64) = (
        0x9e37_79b9_7f4a_7c15,
        0x0123_4567_89ab_cdef,
        0xd1b5_4a32_d192_ed03,
    );

    /// The span's rows through the MLP's stages one after another.
    #[device(chip = 1)]
    fn sequential<H: AxisName, I: AxisName>(
        device: &mut Device,
        mlp: &Linears<H, I>,
        rows: &Value,
        input: &Rows<H>,
    ) -> Rows<H> {
        let live = Live::<(), Span>::read(rows);
        let tile: Tile<H> = live.with(Fill.forward(&mut *device, (input, live)));
        let rows = live.with(tile.value());
        let weights = mlp.up.forward(&mut *device, Begin(()));
        let begun = mlp.up.forward(&mut *device, Begin((weights, rows)));
        let projected = mlp.up.forward(&mut *device, ((begun, rows), &mut ()));
        let product = mlp.activation.forward(&mut *device, live.with(projected));
        let staged = mlp.down.forward(&mut *device, Begin(live.with(product)));
        let output = mlp.down.forward(&mut *device, (live.with(staged), &mut ()));
        let mut stored = Rows::<H>::new();
        Spill.forward(&mut *device, (&mut stored, &output, live));
        stored
    }

    /// Logical weights as the MLP computes with them: gate and up `[I, H]`, down `[H, I]`, each
    /// coefficient its stored value times its channel scale.
    struct Weights {
        hidden: usize,
        width: usize,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl Weights {
        /// Pseudo-random E4M3-representable coefficients of `hidden` inputs and `width`
        /// intermediate features for seeds `(gate, up, down)`.
        fn new(
            (hidden, width): (usize, usize),
            (gate, up, down): (u64, u64, u64),
        ) -> (Self, [Vec<f8e4m3>; 3]) {
            let coefficients = |count, seed| -> Vec<f8e4m3> {
                random(count, seed)
                    .iter()
                    .map(|v| f8e4m3::from_f32(v.to_f32()))
                    .collect()
            };
            let stored = [
                coefficients(width * hidden, gate),
                coefficients(width * hidden, up),
                coefficients(hidden * width, down),
            ];
            let scaled = |values: &[f8e4m3], scale: f32| {
                values
                    .iter()
                    .map(|v| v.to_f32() * scale)
                    .collect::<Vec<f32>>()
            };
            let weights = Self {
                hidden,
                width,
                gate: scaled(&stored[0], Self::GATE),
                up: scaled(&stored[1], Self::GATE),
                down: scaled(&stored[2], Self::DOWN),
            };
            (weights, stored)
        }

        const GATE: f32 = 1.0 / 32.0;
        const DOWN: f32 = 1.0 / 64.0;

        /// `down(bf16(bf16(silu(gate x)) * up x))` of one row, gate and up rounded to BF16.
        fn reference(&self, row: &[f32]) -> Vec<f64> {
            let rounded = |x: f64| f64::from(bf16::from_f32(x as f32).to_f32());
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            };
            let (hidden, width) = (self.hidden, self.width);
            let product: Vec<f32> = (0..width)
                .map(|j| {
                    let gate = rounded(dot(row, &self.gate[j * hidden..][..hidden]));
                    let up = rounded(dot(row, &self.up[j * hidden..][..hidden]));
                    rounded(rounded(gate / (1.0 + (-gate).exp())) * up) as f32
                })
                .collect();
            (0..hidden)
                .map(|o| dot(&product, &self.down[o * width..][..width]))
                .collect()
        }
    }

    /// The BF16 MLP of the same logical weights.
    async fn linears<H: AxisName, I: AxisName>(
        device: &mut Device,
        weights: &Weights,
    ) -> Linears<H, I> {
        let bf16s = |values: &[f32]| {
            values
                .iter()
                .map(|v| bf16::from_f32(*v))
                .collect::<Vec<_>>()
        };
        let packed = [bf16s(&weights.gate), bf16s(&weights.up)].concat();
        let gate_up = HostTensor::<bf16, m![{ Symbol<GateUp<I>> }, H]>::from_vec(packed)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let down = HostTensor::<bf16, m![H, I]>::from_vec(bf16s(&weights.down))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        Mlp {
            up: Linear::new(Parameter::new(gate_up)),
            activation: SwiGlu,
            down: Linear::new(Parameter::new(down)),
        }
    }

    /// One MLP over a span at each live row count: the live rows match the reference within
    /// `tolerance` of each row's RMS, an all-zero row stays zero at the floor of its row scales,
    /// and changing the gate, up or down weights alone changes the rows.
    async fn check<H: AxisName, I: AxisName>(
        device: &mut Device,
        mlp: &Linears<H, I>,
        weights: &Weights,
        changed: [&Linears<H, I>; 3],
        tolerance: f64,
    ) {
        let hidden = H::SIZE;
        let mut values = random(Span::SIZE * hidden, 0x2545_f491_4f6c_dd1d);
        let zero = 100;
        values[zero * hidden..][..hidden].fill(bf16::from_f32(0.0));
        let rows: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
        let input = HostTensor::<bf16, m![Span, H]>::from_vec(values)
            .to_hbm::<Chip, Blocked<H, Span>>(&mut device.pdma)
            .await
            .unwrap();
        let run = async |device: &mut Device, mlp: &Linears<H, I>, live: usize| {
            let count = count(live).to_hbm(&mut device.pdma).await.unwrap();
            launch(sequential, (&mut *device, mlp, &count, &input))
                .await
                .unwrap()
                .to_host::<m![Span, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
                .iter()
                .map(|v| f64::from(v.to_f32()))
                .collect::<Vec<f64>>()
        };
        let error = |got: &[f64], expected: &[f64]| {
            let (difference, norm) = got.iter().zip(expected).fold((0.0, 0.0), |(d, n), (g, e)| {
                (d + (g - e) * (g - e), n + e * e)
            });
            (difference / norm).sqrt()
        };
        for live in [1, 200, 300, 512] {
            let output = run(&mut *device, mlp, live).await;
            let zeros = &output[zero * hidden..][..hidden];
            assert!(
                live <= zero || zeros.iter().all(|&v| v == 0.0),
                "{live} live rows, zero row"
            );
            for row in [0, live / 2, live - 1]
                .into_iter()
                .filter(|&row| row != zero)
            {
                let expected = weights.reference(&rows[row * hidden..][..hidden]);
                let got = &output[row * hidden..][..hidden];
                let error = error(got, &expected);
                assert!(
                    error <= tolerance,
                    "{live} live rows, row {row}: relative error {error}"
                );
            }
        }
        let base = run(&mut *device, mlp, 300).await;
        for (part, changed) in ["gate", "up", "down"].into_iter().zip(changed) {
            let other = run(&mut *device, changed, 300).await;
            let at = 299 * hidden..300 * hidden;
            assert!(
                error(&other[at.clone()], &base[at]) > 0.1,
                "changed {part} weights"
            );
        }
    }

    /// The logical weights of `H` inputs and `I` features, and the three that each change one of
    /// the gate, up or down weights.
    fn weights<H: AxisName, I: AxisName>() -> [(Weights, [Vec<f8e4m3>; 3]); 4] {
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)].map(|(g, u, d)| {
            Weights::new((H::SIZE, I::SIZE), (SEEDS.0 + g, SEEDS.1 + u, SEEDS.2 + d))
        })
    }

    /// The BF16 MLP of `H` inputs and `I` features within BF16 rounding of the reference.
    async fn linears_match<H: AxisName, I: AxisName>(device: &mut Device) {
        let [base, changes @ ..] = weights::<H, I>();
        let mlp = linears::<H, I>(&mut *device, &base.0).await;
        let mut changed = Vec::new();
        for (weights, _) in &changes {
            changed.push(linears::<H, I>(&mut *device, weights).await);
        }
        check(
            &mut *device,
            &mlp,
            &base.0,
            [&changed[0], &changed[1], &changed[2]],
            0.02,
        )
        .await;
    }

    /// The BF16 MLP at 4096x12288 within BF16 rounding of the reference.
    #[tokio::test(flavor = "current_thread")]
    async fn matches_the_reference() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        linears_match::<Hidden<4096>, Intermediate<12288>>(&mut device).await;
    }

    /// The BF16 MLP at each listed hidden width and intermediate width, padded feature slices
    /// included, within BF16 rounding of the reference.
    #[tokio::test(flavor = "current_thread")]
    async fn bf16_matches_the_reference_at_every_width() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        linears_match::<Hidden<1024>, Intermediate<3072>>(&mut device).await;
        linears_match::<Hidden<2048>, Intermediate<6144>>(&mut device).await;
        linears_match::<Hidden<2560>, Intermediate<9728>>(&mut device).await;
        linears_match::<Hidden<5120>, Intermediate<14336>>(&mut device).await;
        linears_match::<Hidden<6656>, Intermediate<19968>>(&mut device).await;
    }
}
