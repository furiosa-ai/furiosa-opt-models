//! A greedy readout over a body's normalized rows: it projects each kept row onto the vocabulary
//! and selects its first maximum token.

use super::Readout;
use crate::Module;
use crate::functional::embedding::{embedding, gather::Span, scatter};
use crate::functional::linear::argmax;
use crate::functional::linear::argmax::Selected as Chosen;
use crate::functional::linear::argmax::projected::{Columns, Held, Pass};
use crate::functional::normalization::{Blocked, Spread};
use crate::modules::linear::Linear;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::{Live, Rows};
use crate::tensor::{Chip, prelude::*, scalar::Index, view};
use std::borrow::Borrow;

/// The rows a launch returns tokens of: their count and each one's blocked hidden-row offset.
pub type Selected<Capacity> = (Index, HbmTensor<i32, Chip, m![Capacity]>);

impl Readout<(), ()> {
    /// The rows of span `tile` of the selected ones among a launch's normalized rows `hidden`, in
    /// order, as rows in HBM; rows past the selected ones are unspecified.
    pub(super) fn span<Width: AxisName, Capacity: AxisName>(
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        tile: Live<(), Capacity>,
    ) -> HbmTensor<bf16, Chip, m![Span, Width]> {
        let rows: Spread<Width, Span> = embedding(&mut *context, (hidden, &selected.1, tile));
        scatter(&mut *context, &rows)
    }

    /// The hidden values of the selected rows among a launch's normalized rows `hidden`, in
    /// order, into the first rows of `rows`; called once the rows' last effect is issued.
    pub(crate) fn hidden<Width: AxisName, Capacity: AxisName>(
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        rows: &mut HbmTensor<bf16, Chip, m![Capacity, Width]>,
    ) {
        let chosen = Live::<(), Capacity>::read(&selected.0);
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let span = Self::span(&mut *context, hidden, selected, tile);
            contramap::<_, { Transport::Tdma }, (), _>(
                context,
                (
                    span.view(),
                    view::tile::<
                        m![Capacity],
                        { Span::SIZE },
                        m![ Capacity = { Span::SIZE } #{!} Capacity, Width ],
                        _,
                    >(rows.view_mut(), tile.start()),
                ),
            );
        }
    }
}

/// The projection's weight, bias and the token ranks are HBM tensors, or borrows of them in a
/// borrowed tree.
impl<W, B, I> Readout<Linear<W, B>, I> {
    /// This greedy readout with its bias and token ranks written in data memory, where each call's
    /// passes read them.
    pub(crate) fn stage<H: AxisName, V: AxisName, Chips: M + 'static>(
        &self,
        device: &mut Device,
    ) -> Readout<
        Linear<&HbmTensor<bf16, Chips, m![V, H]>, Columns<H, V, f32, Chips>>,
        Columns<H, V, i32, Chips>,
    >
    where
        W: Borrow<HbmTensor<bf16, Chips, m![V, H]>>,
        B: Borrow<HbmTensor<f32, Chips, m![V]>>,
        I: Borrow<HbmTensor<i32, Chips, m![V]>>,
    {
        Readout(
            Linear::new(
                self.0.weight.borrow(),
                Pass::land(&mut *device, self.0.bias.borrow()),
            ),
            Pass::land(device, self.1.borrow()),
        )
    }

    /// The tokens of the rows `selected` names among a launch's normalized rows `hidden`, a span
    /// a trip, into `tokens`; called once the rows' last effect is issued. Each tile is gathered
    /// straight into the head's operand, so the rows must already hold the final norm.
    pub(crate) fn read<Width: AxisName, V: AxisName, Capacity: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
        selected: &Selected<Capacity>,
        tokens: &mut HbmTensor<i32, Chip, m![Capacity]>,
    ) where
        W: Borrow<HbmTensor<bf16, Chip, m![V, Width]>>,
        B: Borrow<HbmTensor<f32, Chip, m![V]>>,
        I: Borrow<HbmTensor<i32, Chip, m![V]>>,
    {
        // Read after the rows: waiting for the read drains the DMA queue, retiring at once every
        // transfer the rows left pending, whose completion ids and memory the head reuses.
        let chosen = Live::<(), Capacity>::read(&selected.0);
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let head = self.stage::<Width, V, Chip>(&mut *context);
            let source = (hidden, &selected.1, tile);
            tile.tiles::<_, Held<Width>, Held<Width, 2>, Rows<8>>(
                &mut (&mut *context, &mut *tokens),
                (
                    |(device, tokens), index| {
                        head.tile::<Capacity, Held<Width>>(device, source, index, tokens)
                    },
                    |(device, tokens), index| {
                        head.tile::<Capacity, Held<Width, 2>>(device, source, index, tokens)
                    },
                    |(device, tokens), index| {
                        head.tile::<Capacity, Rows<8>>(device, source, index, tokens)
                    },
                ),
            );
        }
    }
}

/// Each row's token; every row of the envelope is projected.
impl<H: AxisName, V: AxisName, R: AxisName, Chips: M + 'static> Module<&Spread<H, R, Chips>>
    for Readout<
        Linear<&HbmTensor<bf16, Chips, m![V, H]>, Columns<H, V, f32, Chips>>,
        Columns<H, V, i32, Chips>,
    >
{
    type Output = Chosen<R, Chips>;

    fn forward(&self, device: &mut Device, input: &Spread<H, R, Chips>) -> Self::Output {
        argmax(device, (input, self.0.weight, &self.0.bias, &self.1))
    }
}

/// The staged readout: its bias and ranks lie in data memory.
impl<Width: AxisName, V: AxisName>
    Readout<
        Linear<&HbmTensor<bf16, Chip, m![V, Width]>, Columns<Width, V, f32>>,
        Columns<Width, V, i32>,
    >
{
    /// Gathers tile `index` of `R` rows of the span `span` of the selected `rows` among `hidden`,
    /// reads it, and stores its tokens where its rows sit among the launch's selected ones.
    fn tile<Capacity: AxisName, R: AxisName>(
        &self,
        device: &mut Device,
        (hidden, rows, span): (
            &HbmTensor<bf16, Chip, Blocked<Width, Capacity>>,
            &HbmTensor<i32, Chip, m![Capacity]>,
            Live<(), Capacity>,
        ),
        index: usize,
        tokens: &mut HbmTensor<i32, Chip, m![Capacity]>,
    ) {
        let rows: Spread<Width, R> = embedding(&mut *device, (hidden, rows, span, index));
        let selected = self.forward(&mut *device, &rows);
        scatter(
            device,
            (&selected, (tokens, span.start() / R::SIZE + index)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::geometry::Hidden as Width;
    use crate::functional::normalization::tests::blocked;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::launch;

    axes![Hidden = 4096, Padded = 152064, Compiled = 131072];

    type Capacity = Rows<1024>;
    type Place = HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>;
    type Tokens = HbmTensor<i32, Chip, m![Capacity]>;
    type SmallHidden = Width<1024>;
    /// A greedy readout over borrowed forms of its projection and its ranks.
    type Head<'w> = Readout<
        Linear<&'w HbmTensor<bf16, Chip, m![Padded, Hidden]>, &'w HbmTensor<f32, Chip, m![Padded]>>,
        &'w HbmTensor<i32, Chip, m![Padded]>,
    >;
    type SmallHead<V> = Readout<
        Linear<HbmTensor<bf16, Chip, m![V, SmallHidden]>, HbmTensor<f32, Chip, m![V]>>,
        HbmTensor<i32, Chip, m![V]>,
    >;

    /// The checkpoint's tokens; the compiled vocabulary pads them.
    const LIVE: usize = 151_936 - 256;
    const SMALL_LIVE: usize = 151_936;
    /// Tokens of the rows' cases: the first and second features' own, two tied on the third.
    const FIRST: usize = 5;
    const SECOND: usize = 9;
    const TIED: usize = 77;
    const LATER: usize = 100;

    #[device(chip = 1)]
    fn choose<V: AxisName, R: AxisName>(
        device: &mut Device,
        head: &SmallHead<V>,
        input: &HbmTensor<bf16, Chip, m![R, SmallHidden]>,
    ) -> HbmTensor<i32, Chip, m![R]> {
        let input = contramap::<Spread<SmallHidden, R>, { Transport::Tdma }, (), _>(device, input);
        let tokens = head
            .stage::<SmallHidden, V, Chip>(&mut *device)
            .forward(&mut *device, &input);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &tokens)
    }

    /// The tokens the head reads of the selected rows among a launch's rows.
    #[device(chip = 1)]
    fn read_out(
        device: &mut Device,
        head: &Head<'_>,
        selected: &Selected<Capacity>,
        input: &Place,
    ) -> Tokens {
        let mut tokens = Tokens::new();
        head.read::<Hidden, Padded, Capacity>(device, input, selected, &mut tokens);
        tokens
    }

    /// Greedy readout selects each row's first maximum among the checkpoint's tokens across ties
    /// and pass boundaries, never a padded row, at every row envelope, also when the compiled
    /// vocabulary pads a checkpoint that no head tiles exactly.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_first_maximum() {
        selects_first_maximum_of::<Padded, Rows<8>>(SMALL_LIVE).await;
        selects_first_maximum_of::<Padded, Rows<32>>(SMALL_LIVE).await;
        selects_first_maximum_of::<Padded, Rows<64>>(SMALL_LIVE).await;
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
        let mut weight = vec![bf16::from_f32(0.0); V::SIZE * SmallHidden::SIZE];
        for token in 0..V::SIZE {
            for row in 0..R::SIZE {
                weight[token * SmallHidden::SIZE + 2 * row] = bf16::from_f32(-1.0);
            }
        }
        let mut input = vec![bf16::from_f32(0.0); R::SIZE * SmallHidden::SIZE];
        for row in 0..R::SIZE {
            input[row * SmallHidden::SIZE + 2 * row] = bf16::from_f32(1.0);
            input[row * SmallHidden::SIZE + 2 * row + 1] = bf16::from_f32(1.0);
            for &(token, value) in case(row).0 {
                // Two BF16 coefficients preserve the FP32 next_down case through the contraction.
                let high = bf16::from_f32(value);
                let low = bf16::from_f32(value - high.to_f32());
                assert_eq!(high.to_f32() + low.to_f32(), value);
                weight[token * SmallHidden::SIZE + 2 * row] = high;
                weight[token * SmallHidden::SIZE + 2 * row + 1] = low;
            }
        }
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = HostTensor::<bf16, m![V, SmallHidden]>::from_vec(weight)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let input = HostTensor::<bf16, m![R, SmallHidden]>::from_vec(input)
            .to_hbm::<Chip, m![R, SmallHidden]>(&mut device.pdma)
            .await
            .unwrap();
        let mask = (0..V::SIZE).map(|token| if token < live { 0.0 } else { f32::MIN });
        let mask = HostTensor::<f32, m![V]>::from_vec(mask)
            .to_hbm::<Chip, m![V]>(&mut device.pdma)
            .await
            .unwrap();
        let ranks =
            HostTensor::<i32, m![V]>::from_vec((0..V::SIZE).map(|i| (V::SIZE - 1 - i) as i32))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let head = Readout(Linear::new(weight, mask), ranks);
        let tokens = launch(choose, (&mut device, &head, &input))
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

    /// Row `row`'s feature values: a feature of its own, the first two, the third, or the second.
    fn features(row: usize) -> &'static [usize] {
        const CASES: [&[usize]; 4] = [&[], &[0, 1], &[2], &[1]];
        CASES[row % 4]
    }

    /// Row `row`'s token: its own, the first of two tied, or the second feature's.
    fn token(row: usize) -> usize {
        match row % 4 {
            0 => 1000 + row,
            1 => FIRST,
            2 => TIED,
            _ => SECOND,
        }
    }

    /// Each selected row's first maximum among the checkpoint's tokens, in selection order, read
    /// from a launch's rows.
    #[tokio::test(flavor = "current_thread")]
    async fn reads_each_selected_rows_first_maximum() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let rows = 520;
        let mut input = vec![bf16::from_f32(0.0); Capacity::SIZE * Hidden::SIZE];
        for row in 0..rows {
            let own = [8 + row];
            let set = if row % 4 == 0 {
                &own[..]
            } else {
                features(row)
            };
            for &feature in set {
                input[row * Hidden::SIZE + feature] = bf16::from_f32(1.0);
            }
        }
        let mut weight = vec![bf16::from_f32(0.0); Padded::SIZE * Hidden::SIZE];
        let mut set = |token: usize, feature: usize, value: f32| {
            weight[token * Hidden::SIZE + feature] = bf16::from_f32(value);
        };
        set(FIRST, 0, 1.0);
        set(SECOND, 1, 1.0);
        set(TIED, 2, 1.0);
        set(LATER, 2, 1.0);
        // The first padded token and the last outscore every checkpoint token.
        for feature in 0..3 {
            set(LIVE, feature, 4.0);
            set(Padded::SIZE - 1, feature, 4.0);
        }
        for row in (0..rows).step_by(4) {
            set(1000 + row, 8 + row, 1.0);
        }
        let place = |values: Vec<bf16>| {
            HostTensor::<bf16, Blocked<Hidden, Capacity>>::from_vec(blocked(
                &values,
                Hidden::SIZE,
                16,
            ))
        };
        let input_rows = place(input.clone())
            .to_hbm::<Chip, Blocked<Hidden, Capacity>>(&mut device.pdma)
            .await
            .unwrap();
        let count =
            |value: usize| HostTensor::<i32, m![1]>::from_vec([i32::try_from(value).unwrap()]);
        let weight = HostTensor::<bf16, m![Padded, Hidden]>::from_vec(weight)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mask = (0..Padded::SIZE).map(|token| if token < LIVE { 0.0 } else { f32::MIN });
        let mask = HostTensor::<f32, m![Padded]>::from_vec(mask)
            .to_hbm::<Chip, m![Padded]>(&mut device.pdma)
            .await
            .unwrap();
        let ranks = HostTensor::<i32, m![Padded]>::from_vec(
            (0..Padded::SIZE).map(|i| (Padded::SIZE - 1 - i) as i32),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        // Out of order across both spans, the last span partial; none, and a tile of eight.
        let chosen: Vec<usize> = (0..140).map(|index| (index * 37 + 11) % rows).collect();
        for selection in [&chosen[..], &[], &[517, 2, 513, 1, 0]] {
            let mut offsets = vec![0; Capacity::SIZE];
            for (slot, &row) in selection.iter().enumerate() {
                offsets[slot] = i32::try_from(row * 32).unwrap();
            }
            let selected = (
                count(selection.len())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                HostTensor::<i32, m![Capacity]>::from_vec(offsets)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
            let head: Head<'_> = Readout(Linear::new(&weight, &mask), &ranks);
            let tokens = launch(read_out, (&mut device, &head, &selected, &input_rows))
                .await
                .unwrap();
            let tokens = tokens
                .to_host::<m![Capacity]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (slot, &row) in selection.iter().enumerate() {
                assert_eq!(tokens[slot] as usize, token(row), "slot {slot} row {row}");
            }
        }
    }
}
