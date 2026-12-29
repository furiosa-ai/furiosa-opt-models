//! Recurrent mixers with caller-owned convolution windows and recurrence state, and the projection,
//! causal convolution and gating around their selective scan.

use core::marker::PhantomData;

use crate::Module;
use crate::ops::linear::Affine;
use furiosa_opt_std::prelude::*;

/// Per-layer state: the convolution window and the recurrent scan's accumulated state.
#[derive(DeviceSend)]
pub struct Ssm<Convolution, Recurrence> {
    pub convolution: Convolution,
    pub recurrence: Recurrence,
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

/// A Mamba layer whose time steps come from its input, and B and C from the convolution.
#[derive(DeviceSend)]
pub struct Mamba2<Projection, Time, Convolution, Recurrence, Gate, Output> {
    pub projection: Projection,
    /// The time steps of each input row.
    pub time: Time,
    pub convolution: Convolution,
    pub recurrence: Recurrence,
    pub gate: Gate,
    pub output: Output,
}

/// The env is the segment lengths; the state is the layer's state.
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
    T,
    Z,
    B,
    C,
    V,
    W,
    O,
    Projection,
    Time,
    Convolution,
    Recurrence,
    Gate,
    Output,
> Module<(&X, &'e L, &'s mut &'c mut Ssm<H, R>)>
    for Mamba2<Projection, Time, Convolution, Recurrence, Gate, Output>
where
    Projection: for<'x> Module<&'x X, Output = (Y, G)>,
    Time: for<'x> Module<&'x X, Output = T>,
    Convolution: for<'a, 'b> Module<(&'a Y, &'e L, &'b mut H), Output = (Z, B, C)>,
    Recurrence: for<'a, 'b> Module<((&'a Z, &'a T, &'a B, &'a C), &'e L, &'b mut R), Output = V>,
    Gate: for<'a, 'b> Module<(&'a V, &'b G), Output = W>,
    Output: for<'x> Module<&'x W, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, segments, state): (&X, &'e L, &'s mut &'c mut Ssm<H, R>),
    ) -> O {
        let (hidden, gate) = self.projection.forward(&mut *device, input);
        let time = self.time.forward(&mut *device, input);
        let (hidden, b, c) = self
            .convolution
            .forward(&mut *device, (&hidden, segments, &mut state.convolution));
        let hidden = self.recurrence.forward(
            &mut *device,
            ((&hidden, &time, &b, &c), segments, &mut state.recurrence),
        );
        let hidden = self.gate.forward(&mut *device, (&hidden, &gate));
        self.output.forward(device, &hidden)
    }
}

/// Project each row into packed recurrent features, with zero or one bias tensor.
#[derive(DeviceSend)]
pub struct InputProjection<Weight, Bias>(pub Affine<Weight, Bias>);

/// Combined width of the input and gate projections, each Intermediate features wide.
#[derive(Clone, Debug)]
pub struct ProjectionWidth<Intermediate>(PhantomData<Intermediate>);

impl<Intermediate: AxisName> AxisName for ProjectionWidth<Intermediate> {
    const NAME: Ident = Ident::new("ProjectionWidth");
    const SIZE: usize = 2 * Intermediate::SIZE;
}

/// Packed [gate, x, B, C] projection width.
#[derive(Clone, Debug)]
pub struct Projected<Intermediate, Groups, State>(PhantomData<(Intermediate, Groups, State)>);

impl<Intermediate: AxisName, Groups: AxisName, State: AxisName> AxisName
    for Projected<Intermediate, Groups, State>
{
    const NAME: Ident = Ident::new("Projected");
    const SIZE: usize = 2 * Intermediate::SIZE + 2 * Groups::SIZE * State::SIZE;
}

/// Packed x features followed by the grouped B and C state coefficients, which one causal
/// convolution convolves.
#[derive(Clone, Debug)]
pub struct Channels<Intermediate, Groups, State>(PhantomData<(Intermediate, Groups, State)>);

impl<Intermediate: AxisName, Groups: AxisName, State: AxisName> AxisName
    for Channels<Intermediate, Groups, State>
{
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = Intermediate::SIZE + 2 * Groups::SIZE * State::SIZE;
}

/// Causal depthwise convolution and SiLU, updating only live history rows.
#[derive(DeviceSend)]
pub struct Convolution<Weight, Bias> {
    /// Depthwise weights shaped [width, 1, kernel].
    pub weight: Weight,
    /// Zero or one per-feature bias tensor.
    pub bias: Bias,
}

/// Oldest-to-newest K-1 rows retained by a K-tap causal convolution.
#[derive(Clone, Debug)]
pub struct ConvolutionWindow<Kernel>(PhantomData<Kernel>);

impl<Kernel: AxisName> AxisName for ConvolutionWindow<Kernel> {
    const NAME: Ident = Ident::new("ConvolutionWindow");
    const SIZE: usize = Kernel::SIZE - 1;
}

/// Multiply FP32 recurrence output by SiLU(gate), rounding once to BF16.
#[derive(Default, DeviceSend)]
pub struct Gate;

/// SiLU gating and weighted RMS normalization, rounded once to BF16: HF's `MambaRMSNormGated`.
/// `NORM_FIRST` is a checkpoint's `norm_before_gate`.
#[derive(DeviceSend)]
pub struct RmsNormGated<Weight, Epsilon, const NORM_FIRST: bool> {
    /// Per-feature normalization multiplier.
    pub weight: Weight,
    /// FP32 scalar added to the mean square before taking its square root.
    pub epsilon: Epsilon,
}
