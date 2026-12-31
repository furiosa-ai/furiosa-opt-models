//! The head that chooses each kept row's token: its vocabulary scores and their first maximum.

use crate::Module;
use crate::functional::linear;
use crate::functional::linear::stream::{Columns, land_columns};
use crate::functional::normalization::Spread;
use crate::modules::language::Argmax;
use crate::modules::linear::{Affine, Biased};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Each row's first maximum among a padded vocabulary's tokens: the head's logits reach the argmax
/// pass by pass, as candidates, so no row's logits are stored whole.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Greedy<H: AxisName, V: AxisName, Head = Biased<H, V>, Select = Argmax<V>> {
    /// The projection onto the padded vocabulary; its bias is zero for the checkpoint's tokens and
    /// the lowest finite score for the padded rows.
    pub head: Head,
    /// The first maximum of each row's logits.
    pub argmax: Select,
    pub shape: PhantomData<(H, V)>,
}

impl<H: AxisName, V: AxisName, Head, Select> Greedy<H, V, Head, Select> {
    pub const fn new(head: Head, argmax: Select) -> Self {
        Self {
            head,
            argmax,
            shape: PhantomData,
        }
    }
}

/// A greedy head with its bias and the argmax's indices in data memory, where each call's passes
/// read them.
pub(crate) type InDm<'a, H, V, Chips = Chip> = Greedy<
    H,
    V,
    Affine<&'a HbmTensor<bf16, Chips, m![V, H]>, Columns<H, V, f32, Chips>>,
    Argmax<V, Chips, Columns<H, V, i32, Chips>>,
>;

/// A greedy head whose projection's weight, bias and argmax ranks are held as `W`, `B` and `I`:
/// HBM tensors, or borrows of them in a borrowed tree.
pub(super) type Tree<H, V, W, B, I, Chips = Chip> = Greedy<H, V, Affine<W, B>, Argmax<V, Chips, I>>;

impl<H: AxisName, V: AxisName, W, B, I, Chips: M + 'static> Tree<H, V, W, B, I, Chips>
where
    W: Borrow<HbmTensor<bf16, Chips, m![V, H]>>,
    B: Borrow<HbmTensor<f32, Chips, m![V]>>,
    I: Borrow<HbmTensor<i32, Chips, m![V]>>,
{
    /// This head with its bias and indices written in data memory.
    pub(crate) fn to_dm(&self, device: &mut Device) -> InDm<'_, H, V, Chips> {
        Greedy::new(
            Affine::new(
                self.head.weight.borrow(),
                land_columns(device, self.head.bias.borrow()),
            ),
            self.argmax.to_dm(device),
        )
    }
}

/// Each row's token; every row of the envelope is projected.
impl<H: AxisName, V: AxisName, R: AxisName, Chips: M + 'static> Module<&Spread<H, R, Chips>>
    for InDm<'_, H, V, Chips>
{
    type Output = linear::argmax::Selected<R, Chips>;

    fn forward(&self, device: &mut Device, input: &Spread<H, R, Chips>) -> Self::Output {
        let mut candidates = self.argmax.candidates::<R>();
        self.head.forward(&mut *device, (input, &mut candidates));
        self.argmax.forward(device, candidates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::geometry::Hidden as Width;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::live::Rows;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    type Hidden = Width<1024>;
    const LIVE: usize = 151_936;
    axes![Padded = 152_064, Compiled = 131_072];

    #[device(chip = 1)]
    fn selected<V: AxisName, R: AxisName>(
        device: &mut Device,
        head: &Greedy<Hidden, V>,
        input: &HbmTensor<bf16, Chip, m![R, Hidden]>,
    ) -> HbmTensor<i32, Chip, m![R]> {
        let input = contramap::<Spread<Hidden, R>, { Transport::Tdma }, (), _>(device, input);
        let tokens = head.to_dm(&mut *device).forward(&mut *device, &input);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &tokens)
    }

    /// Greedy selects each row's first maximum among the checkpoint's tokens across ties and pass
    /// boundaries, never a padded row, at every row envelope, also when the compiled vocabulary
    /// pads a checkpoint that no head tiles exactly.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_first_maximum() {
        selects_first_maximum_of::<Padded, Rows<8>>(LIVE).await;
        selects_first_maximum_of::<Padded, Rows<32>>(LIVE).await;
        selects_first_maximum_of::<Padded, Rows<64>>(LIVE).await;
        selects_first_maximum_of::<Compiled, Rows<16>>(128_256).await;
    }

    /// Row `r` runs case `r % 9` on its own pair of input columns, of `live` checkpoint tokens
    /// compiled on `V`.
    async fn selects_first_maximum_of<V: AxisName, R: AxisName>(live: usize) {
        let cases: [(&[(usize, f32)], usize); 9] = [
            (&[(42, 5.0)], 42),
            (&[(7, 5.0), (V::SIZE / 3 + 19, 5.0)], 7),
            (
                &[(live - 1, 5.0), (live, 10.0), (V::SIZE - 1, 10.0)],
                live - 1,
            ),
            (&[(0, 5.0f32.next_down()), (live - 1, 5.0)], live - 1),
            (&[(2 * V::SIZE / 3 + 5, 3.0)], 2 * V::SIZE / 3 + 5),
            (&[(1234, -0.5), (1233, -0.5)], 1233),
            (
                &[(V::SIZE / 3 - 1, 2.0), (V::SIZE / 3, 2.0)],
                V::SIZE / 3 - 1,
            ),
            (&[(99_999, 7.0)], 99_999),
            (&[(live - 1, 3.0), (live, 3.0)], live - 1),
        ];
        let case = |row: usize| cases[row % cases.len()];
        let mut weight = vec![bf16::from_f32(0.0); V::SIZE * Hidden::SIZE];
        for token in 0..V::SIZE {
            for row in 0..R::SIZE {
                weight[token * Hidden::SIZE + 2 * row] = bf16::from_f32(-1.0);
            }
        }
        let mut input = vec![bf16::from_f32(0.0); R::SIZE * Hidden::SIZE];
        for row in 0..R::SIZE {
            input[row * Hidden::SIZE + 2 * row] = bf16::from_f32(1.0);
            input[row * Hidden::SIZE + 2 * row + 1] = bf16::from_f32(1.0);
            for &(token, value) in case(row).0 {
                // Two BF16 coefficients preserve the FP32 next_down case through the contraction.
                let high = bf16::from_f32(value);
                let low = bf16::from_f32(value - high.to_f32());
                assert_eq!(high.to_f32() + low.to_f32(), value);
                weight[token * Hidden::SIZE + 2 * row] = high;
                weight[token * Hidden::SIZE + 2 * row + 1] = low;
            }
        }
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = HostTensor::<bf16, m![V, Hidden]>::from_vec(weight)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let input = HostTensor::<bf16, m![R, Hidden]>::from_vec(input)
            .to_hbm::<Chip, m![R, Hidden]>(&mut device.pdma)
            .await
            .unwrap();
        let mask = (0..V::SIZE).map(|token| if token < live { 0.0 } else { f32::MIN });
        let mask = HostTensor::<f32, m![V]>::from_vec(mask)
            .to_hbm::<Chip, m![V]>(&mut device.pdma)
            .await
            .unwrap();
        let argmax = Argmax::<V>::new(
            HostTensor::<i32, m![V]>::from_vec((0..V::SIZE).map(|i| (V::SIZE - 1 - i) as i32))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let head = Greedy::<Hidden, V>::new(Affine::new(weight, mask), argmax);
        let tokens = launch(selected, (&mut device, &head, &input))
            .await
            .unwrap()
            .to_host::<m![R]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, &token) in tokens.iter().enumerate() {
            assert_eq!(token as usize, case(row).1, "row {row}");
        }
    }
}
