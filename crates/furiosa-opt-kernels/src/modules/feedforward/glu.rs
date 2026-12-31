//! The gated MLP: `down(activation(gate(x)) * up(x))`, three linears around an activation and a
//! product.

use crate::Module;
use crate::functional::activation::swiglu;
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::linear::rows::KeptOutputs;
use crate::functional::linear::sharded::Sharded;
use crate::modules::activation::Silu;
use crate::modules::elementwise::Multiply;
use crate::modules::linear::Affine;
use crate::tensor::live::Live;
use crate::tensor::memory::{Memory, Transfer};
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;

/// Computes `down(activation(gate(x)) * up(x))`; the linears are its checkpoint's `gate_proj`,
/// `up_proj` and `down_proj`.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Glu<Gate, Activation, Up, Multiply, Down> {
    pub gate_proj: Gate,
    #[transfer(flatten)]
    pub activation: Activation,
    pub up_proj: Up,
    #[transfer(flatten)]
    pub multiply: Multiply,
    pub down_proj: Down,
}

impl<'x, X, G, A, U, P, O, Gate, Activation, Up, Multiply, Down> Module<&'x X>
    for Glu<Gate, Activation, Up, Multiply, Down>
where
    Gate: Module<&'x X, Output = G>,
    Activation: for<'g> Module<&'g G, Output = A>,
    Up: Module<&'x X, Output = U>,
    Multiply: for<'y> Module<(&'y A, &'y U), Output = P>,
    Down: for<'p> Module<&'p P, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> O {
        let gate = self.gate_proj.forward(&mut *device, input);
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.up_proj.forward(&mut *device, input);
        let prod = self.multiply.forward(&mut *device, (&gate, &up));
        self.down_proj.forward(device, &prod)
    }
}

/// The gated features of sharded projections over prompt panels, one pass a panel.
impl<I, O, WholeI, WholeO, H, R, T, C, X, Down, Out>
    Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Glu<
        Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>,
        Silu,
        Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>,
        Multiply,
        Down,
    >
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
    Down: for<'x> Module<
            &'x Live<FeaturePanels<O, KeptOutputs<I, O, T>, R, T, C>, R, T>,
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        let Glu {
            gate_proj: gate,
            activation: Silu,
            up_proj: up,
            multiply: Multiply,
            down_proj: down,
        } = self;
        let gated = input.with(swiglu(
            device,
            (
                gate.weight.tensor(),
                up.weight.tensor(),
                input.value(),
                &input.with(()),
            ),
        ));
        down.forward(device, &gated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::activation::swiglu::Intermediate;
    use crate::functional::activation::swiglu::tests::{inputs, oracle, weights};
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::linear::Groups;
    use crate::functional::normalization::Spread;
    use crate::modules::activation::Silu;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::Chip;
    use crate::tensor::live::tests::count;
    use crate::tensor::live::{Live, Rows};
    use crate::tensor::scalar::Index;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    /// BF16 gate, up and down projections around SiLU and the product.
    type Bf16<H, I> = Glu<
        Affine<HbmTensor<bf16, Chip, m![I, H]>, ()>,
        Silu,
        Affine<HbmTensor<bf16, Chip, m![I, H]>, ()>,
        Multiply,
        Affine<HbmTensor<bf16, Chip, m![H, I]>, ()>,
    >;

    async fn projection<Out: AxisName, In: AxisName>(
        device: &mut Device,
        weight: Vec<bf16>,
    ) -> Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()> {
        Affine::new(
            HostTensor::<bf16, m![Out, In]>::from_vec(weight)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            (),
        )
    }

    #[device(chip = 1)]
    fn projected<H: AxisName, I: AxisName, R: AxisName>(
        device: &mut Device,
        mlp: &Bf16<H, I>,
        rows: &Index,
        input: &HbmTensor<bf16, Chip, m![R, H]>,
    ) -> HbmTensor<bf16, Chip, m![R, H]>
    where
        Bf16<H, I>: for<'x> Module<&'x Live<Spread<H, R>, R>, Output = Live<Spread<H, R>, R>>,
    {
        let value = contramap::<Spread<H, R>, { Transport::Tdma }, (), _>(device, input);
        let output = mlp.forward(&mut *device, &Live::<(), R>::read(rows).with(value));
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, output.value())
    }

    /// Every live row gives the oracle's row, at every row live, at a partial last group and at
    /// all but one group.
    async fn check<H: AxisName, I: AxisName, R: AxisName>()
    where
        Bf16<H, I>: for<'x> Module<&'x Live<Spread<H, R>, R>, Output = Live<Spread<H, R>, R>>,
    {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let [gate, up, down] = weights(H::SIZE, I::SIZE);
        let mlp: Bf16<H, I> = Glu {
            gate_proj: projection(&mut device, gate).await,
            activation: Silu,
            up_proj: projection(&mut device, up).await,
            multiply: Multiply,
            down_proj: projection(&mut device, down).await,
        };
        let inputs = inputs(R::SIZE, H::SIZE);
        let expected = oracle(&inputs, H::SIZE, I::SIZE);
        let input = HostTensor::<bf16, m![R, H]>::from_vec(inputs)
            .to_hbm::<Chip, m![R, H]>(&mut device.pdma)
            .await
            .unwrap();
        let groups = <Groups<R> as M>::SIZE;
        let lanes = R::SIZE / groups;
        for live in [R::SIZE, R::SIZE - lanes + 1, (groups - 1) * lanes, 1] {
            let rows = count(live).to_hbm(&mut device.pdma).await.unwrap();
            let output = launch(projected, (&mut device, &mlp, &rows, &input))
                .await
                .unwrap()
                .to_host::<m![R, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, (got, &(expected, ulps))) in output.iter().zip(&expected).enumerate() {
                let (row, column) = (index / H::SIZE, index % H::SIZE);
                let got = got.to_f32();
                assert!(
                    row >= live || (got - expected).abs() <= 0.03 * expected.abs().max(1.0) + ulps,
                    "{live} live rows, row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    /// Each decoder width's MLP matches the oracle on sixteen rows.
    #[tokio::test(flavor = "current_thread")]
    async fn matches_the_oracle_at_every_width() {
        check::<Hidden<1024>, Intermediate<3072>, Rows<16>>().await;
        check::<Hidden<2048>, Intermediate<6144>, Rows<16>>().await;
        check::<Hidden<2560>, Intermediate<9728>, Rows<16>>().await;
        check::<Hidden<4096>, Intermediate<12288>, Rows<16>>().await;
        check::<Hidden<4096>, Intermediate<14336>, Rows<16>>().await;
        check::<Hidden<5120>, Intermediate<25600>, Rows<16>>().await;
    }

    /// Above sixteen rows every row group reaches the down projection and the groups stay apart.
    #[tokio::test(flavor = "current_thread")]
    async fn keeps_row_groups_apart_above_sixteen_rows() {
        check::<Hidden<4096>, Intermediate<12288>, Rows<64>>().await;
    }
}
