//! Mamba: a decoder whose layers scan a selective state space.
//!
//! - The mixer is twice as wide as its rows, with a 16-feature state, a 4-tap causal convolution,
//!   and time steps projected through `ceil(hidden_size / 16)` features.
//! - The head reads the embedding's table, and the residual rows stay in FP32.

use crate::Module;
use crate::modules::activation::Softplus;
use crate::modules::elementwise::{Add, Convert as Cast};
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::recurrent::Ssm;
use crate::modules::recurrent::{CausalConvolution, SelectiveScan};
use crate::modules::{language, recurrent, residual};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Model<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
> = language::Readout<
    Decoder<Vocabulary, Width, Intermediate, Kernel, State, Rank, LAYERS, BIAS, CONVOLUTION_BIAS>,
    Head<Width, Vocabulary>,
>;

#[derive(DeviceSend)]
pub struct CastEmbedding<Embedding, Scalar = f32> {
    pub lookup: Embedding,
    pub scalar: PhantomData<Scalar>,
}

impl<I, Y, Z, Embedding, Scalar> Module<I> for CastEmbedding<Embedding, Scalar>
where
    Embedding: Module<I, Output = Y>,
    Cast<Scalar>: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: I) -> Z {
        let embedded = self.lookup.forward(&mut *device, input);
        Cast::<Scalar>::default().forward(device, &embedded)
    }
}

#[derive(DeviceSend)]
pub struct ResidualBranch<Norm, Mixer> {
    pub norm: Norm,
    pub mixer: Mixer,
}

impl<I, A, B, C, O, Norm, Mixer, Env, S> Module<(I, Env, S)> for ResidualBranch<Norm, Mixer>
where
    Cast<bf16>: Module<I, Output = A>,
    Norm: for<'a> Module<&'a A, Output = B>,
    Mixer: for<'b> Module<(&'b B, Env, S), Output = C>,
    Cast<f32>: for<'c> Module<&'c C, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (I, Env, S)) -> O {
        let hidden = Cast::<bf16>::default().forward(&mut *device, input);
        let hidden = self.norm.forward(&mut *device, &hidden);
        let hidden = self.mixer.forward(&mut *device, (&hidden, env, state));
        Cast::<f32>::default().forward(device, &hidden)
    }
}

#[derive(DeviceSend)]
pub struct Selection<Rank, B, C> {
    pub rank: Rank,
    pub b: B,
    pub c: C,
}

impl<'x, X, Rank, B, C> Module<&'x X> for Selection<Rank, B, C>
where
    Rank: Module<&'x X>,
    B: Module<&'x X>,
    C: Module<&'x X>,
{
    type Output = (Rank::Output, B::Output, C::Output);

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let rank = self.rank.forward(&mut *device, input);
        let b = self.b.forward(&mut *device, input);
        let c = self.c.forward(device, input);
        (rank, b, c)
    }
}

#[derive(DeviceSend)]
pub struct TimeStep<Projection> {
    pub projection: Projection,
}

impl<I, Y, Z, Projection> Module<I> for TimeStep<Projection>
where
    Projection: Module<I, Output = Y>,
    Softplus: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: I) -> Z {
        let projected = self.projection.forward(&mut *device, input);
        Softplus.forward(device, &projected)
    }
}

#[derive(DeviceSend)]
pub struct CastHead<Projection> {
    pub projection: Projection,
}

impl<I, A, B, O, Projection> Module<I> for CastHead<Projection>
where
    Cast<bf16>: Module<I, Output = A>,
    Projection: for<'a> Module<&'a A, Output = B>,
    Cast<f32>: for<'b> Module<&'b B, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = Cast::<bf16>::default().forward(&mut *device, input);
        let logits = self.projection.forward(&mut *device, &hidden);
        Cast::<f32>::default().forward(device, &logits)
    }
}

pub type Decoder<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
> = Body<
    CastEmbedding<
        language::Embedding<
            Vocabulary,
            Width,
            m![1],
            HbmTensor<bf16, m![1], m![Vocabulary, Width]>,
        >,
    >,
    [Layer<Width, Intermediate, Kernel, State, Rank, BIAS, CONVOLUTION_BIAS>; LAYERS],
    Norm<Width>,
>;

/// Embeds the tokens, runs the layers unrolled, each with its own state, and normalizes.
pub type Body<Embedding, Layers, Norm> =
    language::Normalized<language::Backbone<Embedding, Layers>, Norm>;

/// The cast and norm of the residual rows are composite, so they lead the branch: a residual's norm
/// place holds one norm.
type Layer<
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
> = residual::Residual<
    (),
    ResidualBranch<
        Norm<Width>,
        Mixer<Width, Intermediate, Kernel, State, Rank, BIAS, CONVOLUTION_BIAS>,
    >,
    Add,
>;

pub type Norm<Width> = RmsNorm<Width, Scalar<f32>, m![1], HbmTensor<bf16, m![1], m![Width]>>;

/// The time steps are `softplus(dt_proj(x_proj(x)))`, as HF's slow path computes them.
pub type Mixer<
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
> = Mamba<
    linear::Linear<
        HbmTensor<bf16, m![1], m![2, Intermediate, Width]>,
        [HbmTensor<bf16, m![1], m![2, Intermediate]>; BIAS],
    >,
    CausalConvolution<
        HbmTensor<bf16, m![1], m![Intermediate, 1, Kernel]>,
        [HbmTensor<bf16, m![1], m![Intermediate]>; CONVOLUTION_BIAS],
    >,
    Selection<Linear<Intermediate, Rank>, Linear<Intermediate, State>, Linear<Intermediate, State>>,
    TimeStep<Linear<Rank, Intermediate, 1>>,
    SelectiveScan<
        HbmTensor<f32, m![1], m![Intermediate, State]>,
        HbmTensor<f32, m![1], m![Intermediate]>,
    >,
    SiluGate,
    Linear<Intermediate, Width, BIAS>,
>;

pub type Linear<In, Out, const BIAS: usize = 0, D = bf16> =
    linear::Linear<HbmTensor<D, m![1], m![Out, In]>, [HbmTensor<D, m![1], m![Out]>; BIAS]>;

pub type Head<Width, Vocabulary> = CastHead<Linear<Width, Vocabulary>>;

pub type State<Width, Kernel, Recurrence> = recurrent::Ssm<
    HbmTensor<f32, m![1], m![Width, Kernel]>,
    HbmTensor<f32, m![1], m![Width, Recurrence]>,
>;

/// The mixer's axes, and those its rows' width fixes.
pub mod axis {
    use furiosa_opt_std::prelude::*;
    use std::marker::PhantomData;

    axes![State = 16, Kernel = 4, Vocabulary = 50280];

    /// Features of the mixer of rows of `H` features: `expand * hidden_size`, `expand` 2.
    #[derive(Clone, Debug)]
    pub struct Intermediate<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Intermediate<H> {
        const NAME: Ident = Ident::new("Intermediate");
        const SIZE: usize = 2 * H::SIZE;
    }

    /// Features the time steps of rows of `H` features are projected through: `time_step_rank`,
    /// Transformers' `auto`.
    #[derive(Clone, Debug)]
    pub struct Rank<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Rank<H> {
        const NAME: Ident = Ident::new("Rank");
        const SIZE: usize = H::SIZE.div_ceil(16);
    }
}

/// Projects and convolves segmented input, selects its time-step rank and B and C, scans, then
/// gates and projects the scan output.
#[derive(DeviceSend)]
pub struct Mamba<Projection, Convolution, Selection, Time, Recurrence, Gate, Output> {
    pub projection: Projection,
    pub convolution: Convolution,
    /// The time-step rank, B and C of each convolved row.
    pub selection: Selection,
    /// The time steps from their rank.
    pub time: Time,
    pub recurrence: Recurrence,
    pub gate: Gate,
    pub output: Output,
}

/// The env is the segment lengths every recurrent layer reads; the state is the layer's state.
impl<
    's,
    'c,
    'e,
    X,
    L,
    H,
    R,
    Y,
    G,
    Z,
    K,
    B,
    C,
    T,
    V,
    W,
    O,
    Projection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    Gate,
    Output,
> Module<(&X, &'e L, &'s mut &'c mut Ssm<H, R>)>
    for Mamba<Projection, Convolution, Selection, Time, Recurrence, Gate, Output>
where
    Projection: for<'x> Module<&'x X, Output = (Y, G)>,
    Convolution: for<'a, 'b> Module<(&'a Y, &'e L, &'b mut H), Output = Z>,
    Selection: for<'z> Module<&'z Z, Output = (K, B, C)>,
    Time: for<'k> Module<&'k K, Output = T>,
    Recurrence: for<'a, 'b> Module<((&'a Z, &'a T, &'a B, &'a C), &'e L, &'b mut R), Output = V>,
    Gate: for<'a, 'b> Module<(&'a V, &'b G), Output = W>,
    Output: for<'x> Module<&'x W, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, segments, state): (&X, &'e L, &'s mut &'c mut Ssm<H, R>),
    ) -> O {
        let (hidden, gate) = self.projection.forward(&mut *device, hidden);
        let hidden = self
            .convolution
            .forward(&mut *device, (&hidden, segments, &mut state.convolution));
        let (rank, b, c) = self.selection.forward(&mut *device, &hidden);
        let time = self.time.forward(&mut *device, &rank);
        let hidden = self.recurrence.forward(
            &mut *device,
            ((&hidden, &time, &b, &c), segments, &mut state.recurrence),
        );
        let hidden = self.gate.forward(&mut *device, (&hidden, &gate));
        self.output.forward(device, &hidden)
    }
}

/// Multiply FP32 recurrence output by SiLU(gate), rounding once to BF16.
#[derive(Default, DeviceSend)]
pub struct SiluGate;
