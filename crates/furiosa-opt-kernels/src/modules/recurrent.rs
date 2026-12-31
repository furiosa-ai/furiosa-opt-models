//! Recurrent mixers with caller-owned convolution windows and recurrence state, and the projection,
//! causal convolution and gating around their selective scan.

use crate::Module;
use crate::tensor::memory::Rows;
use crate::tensor::scalar::Index;
use furiosa_opt_std::prelude::*;

/// HF's selective scan over `(x, dt, B, C)`: `h = exp(dt A) h + dt B x` and `y = C h + D x`, with
/// `A = -exp(decay)` and the time steps `dt` given. History and output remain FP32 until gating.
#[derive(DeviceSend)]
pub struct SelectiveScan<Decay, Skip> {
    /// `A_log`.
    pub decay: Decay,
    /// `D`, the direct contribution of `x`.
    pub skip: Skip,
}

/// Mamba's scan: a time step and an `A_log` per feature, `B` and `C` per state.
impl<Width: AxisName, State: AxisName, Count: AxisName>
    Module<(
        (
            &Rows<bf16, Count, Width>,
            &Rows<bf16, Count, Width>,
            &Rows<bf16, Count, State>,
            &Rows<bf16, Count, State>,
        ),
        &Index<m![1]>,
        &mut HbmTensor<f32, m![1], m![Width, State]>,
    )>
    for SelectiveScan<HbmTensor<f32, m![1], m![Width, State]>, HbmTensor<f32, m![1], m![Width]>>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            (
                &Rows<bf16, Count, Width>,
                &Rows<bf16, Count, Width>,
                &Rows<bf16, Count, State>,
                &Rows<bf16, Count, State>,
            ),
            &Index<m![1]>,
            &mut HbmTensor<f32, m![1], m![Width, State]>,
        ),
    ) -> Self::Output {
        todo!("NPU selective recurrence: FP32 history and output until gating")
    }
}

/// Mamba2's scan: a time step, an `A_log` and a `D` per head, `B` and `C` per group of heads, the
/// state per head, head feature and state.
impl<
    Width: AxisName,
    Groups: AxisName,
    State: AxisName,
    Heads: AxisName,
    Head: AxisName,
    Count: AxisName,
>
    Module<(
        (
            &Rows<bf16, Count, Width>,
            &Rows<bf16, Count, Heads>,
            &HbmTensor<bf16, m![1], m![Count, Groups, State]>,
            &HbmTensor<bf16, m![1], m![Count, Groups, State]>,
        ),
        &Index<m![1]>,
        &mut HbmTensor<f32, m![1], m![Heads, Head, State]>,
    )> for SelectiveScan<HbmTensor<f32, m![1], m![Heads]>, HbmTensor<f32, m![1], m![Heads]>>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            (
                &Rows<bf16, Count, Width>,
                &Rows<bf16, Count, Heads>,
                &HbmTensor<bf16, m![1], m![Count, Groups, State]>,
                &HbmTensor<bf16, m![1], m![Count, Groups, State]>,
            ),
            &Index<m![1]>,
            &mut HbmTensor<f32, m![1], m![Heads, Head, State]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Width::SIZE == Heads::SIZE * Head::SIZE);
            assert!(Heads::SIZE % Groups::SIZE == 0);
        }
        todo!()
    }
}

/// Per-layer state: the convolution window and the recurrent scan's accumulated state.
#[derive(DeviceSend)]
pub struct Ssm<Convolution, Recurrence> {
    pub convolution: Convolution,
    pub recurrence: Recurrence,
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

/// Causal depthwise convolution and SiLU, updating only live history rows.
#[derive(DeviceSend)]
pub struct CausalConvolution<Weight, Bias> {
    /// Depthwise weights shaped [width, 1, kernel].
    pub weight: Weight,
    /// Zero or one per-feature bias tensor.
    pub bias: Bias,
}
