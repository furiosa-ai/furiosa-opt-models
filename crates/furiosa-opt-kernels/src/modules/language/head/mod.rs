//! Heads that read a body's output: readouts, poolers, and retrieval, sparse and masked heads.

pub use readout::Selected;

use crate::Module;
use crate::ops::functional::embedding::gather::{self, Rows};
use crate::ops::functional::embedding::scatter::Store;
use crate::ops::functional::linear::affine::{self};
use crate::ops::functional::linear::argmax::{self, Argmax};
use crate::ops::functional::linear::stream::{Columns, ToDm};
use crate::ops::functional::linear::{Affine, Biased};
use crate::ops::functional::normalization::span::Span;
use crate::ops::functional::normalization::{Blocked, Spread};
use crate::tensor::live::Live;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::{axis::Tile, parallel::Chip};
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

mod readout;

/// Applies a head to borrowed body output and returns only the head output; the body and the head
/// read under the names their family gives them.
#[derive(Clone, DeviceSend)]
pub struct Readout<Body, Head>(pub Body, pub Head);

impl<Body, Head> Readout<Body, Head> {
    /// The body whose output the head reads, so a family names it through its catalog binding.
    pub type Body = Body;

    /// The head that reads the body's output, so a family names it through its catalog binding.
    pub type Head = Head;

    pub const fn body(&self) -> &Body {
        &self.0
    }

    pub const fn head(&self) -> &Head {
        &self.1
    }
}

impl<Args, Y, Z, Body, Head> Module<Args> for Readout<Body, Head>
where
    Body: Module<Args, Output = Y>,
    Head: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let hidden = self.0.forward(&mut *device, args);
        self.1.forward(device, &hidden)
    }
}

/// Returns both body features and the head output computed from those features.
#[derive(Clone, DeviceSend)]
pub struct FeatureHead<Body, Head> {
    pub body: Body,
    pub head: Head,
}

impl<Args, X, O, Body, Head> Module<Args> for FeatureHead<Body, Head>
where
    Body: Module<Args, Output = X>,
    Head: for<'x> Module<&'x X, Output = O>,
{
    type Output = (X, O);

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let hidden = self.body.forward(&mut *device, args);
        let output = self.head.forward(device, &hidden);
        (hidden, output)
    }
}

/// Runs a body, then passes its hidden output and the caller's pooling operand to a head.
#[derive(Clone, DeviceSend)]
pub struct Pooler<Body, Head> {
    pub body: Body,
    pub head: Head,
}

impl<BodyArgs, C, X, O, Body, Head> Module<(BodyArgs, C)> for Pooler<Body, Head>
where
    Body: Module<BodyArgs, Output = X>,
    Head: for<'b> Module<(&'b X, C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): (BodyArgs, C)) -> Self::Output {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// A borrowed input and pooling operand.
impl<I, C, X, O, Body, Head> Module<&(I, C)> for Pooler<Body, Head>
where
    Body: for<'x> Module<&'x I, Output = X>,
    Head: for<'a, 'b> Module<(&'a X, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &(I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// An exclusively borrowed input, such as one with caller-owned captures, and pooling operand.
impl<I, C, X, O, Body, Head> Module<&mut (I, C)> for Pooler<Body, Head>
where
    Body: for<'i> Module<&'i mut I, Output = X>,
    Head: for<'a, 'b> Module<(&'a X, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &mut (I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, &*operand))
    }
}

/// Pools hidden rows using the supplied operand, then computes sequence scores.
#[derive(Clone, DeviceSend)]
pub struct SequenceHead<Pool, Score> {
    pub pool: Pool,
    pub score: Score,
}

impl<Args, Y, Z, Pool, Score> Module<Args> for SequenceHead<Pool, Score>
where
    Pool: Module<Args, Output = Y>,
    Score: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let pooled = self.pool.forward(&mut *device, args);
        self.score.forward(device, &pooled)
    }
}

/// Produces dense, token and sparse retrieval outputs, each with its own operand.
#[derive(Clone, DeviceSend)]
pub struct RetrievalHead<Dense, Tokens, Sparse> {
    pub dense: Dense,
    pub tokens: Tokens,
    pub sparse: Sparse,
}

impl<'x, X, C, K, S, Y, Z, O, Dense, Tokens, Sparse> Module<(&X, &'x (C, K, S))>
    for RetrievalHead<Dense, Tokens, Sparse>
where
    Dense: for<'b> Module<(&'b X, &'x C), Output = Y>,
    Tokens: for<'b> Module<(&'b X, &'x K), Output = Z>,
    Sparse: for<'b> Module<(&'b X, &'x S), Output = O>,
{
    type Output = (Y, Z, O);

    fn forward(
        &self,
        device: &mut Device,
        (hidden, operands): (&X, &'x (C, K, S)),
    ) -> Self::Output {
        let dense = self.dense.forward(&mut *device, (hidden, &operands.0));
        let tokens = self.tokens.forward(&mut *device, (hidden, &operands.1));
        let sparse = self.sparse.forward(device, (hidden, &operands.2));
        (dense, tokens, sparse)
    }
}

/// Projects hidden features, applies an activation and normalization, then computes logits.
#[derive(Clone, DeviceSend)]
pub struct MaskedHead<Projection, Activation, Norm, Head> {
    pub projection: Projection,
    pub activation: Activation,
    pub norm: Norm,
    pub head: Head,
}

impl<I, P, A, N, O, Projection, Activation, Norm, Head> Module<I>
    for MaskedHead<Projection, Activation, Norm, Head>
where
    Projection: Module<I, Output = P>,
    Activation: for<'p> Module<&'p P, Output = A>,
    Norm: for<'a> Module<&'a A, Output = N>,
    Head: for<'n> Module<&'n N, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        let activated = self.activation.forward(&mut *device, &projected);
        let normalized = self.norm.forward(&mut *device, &activated);
        self.head.forward(device, &normalized)
    }
}

/// Projects hidden features to token logits and pools them with the supplied sparse operand.
#[derive(DeviceSend)]
pub struct SparseHead<Projection, Pool> {
    pub projection: Projection,
    pub pool: Pool,
}

impl<X, C, Y, O, Projection, Pool> Module<(&X, C)> for SparseHead<Projection, Pool>
where
    Projection: for<'x> Module<&'x X, Output = Y>,
    Pool: for<'b> Module<(&'b Y, C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (hidden, operand): (&X, C)) -> O {
        let logits = self.projection.forward(&mut *device, hidden);
        self.pool.forward(device, (&logits, operand))
    }
}

/// Selects hidden rows with a stored offset operand.
#[derive(DeviceSend)]
pub struct SelectRow<Selection, Offset> {
    pub select: Selection,
    pub offset: Offset,
}

impl<X, Y, Selection, Offset> Module<&X> for SelectRow<Selection, Offset>
where
    Selection: for<'a, 'b> Module<(&'a X, &'b Offset), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: &X) -> Y {
        self.select.forward(device, (input, &self.offset))
    }
}

/// Each row's first maximum among a padded vocabulary's tokens: the head's logits reach the argmax
/// pass by pass, as candidates, so no row's logits are stored whole.
#[derive(DeviceSend)]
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
type Tree<H, V, W, B, I, Chips = Chip> = Greedy<H, V, Affine<W, B>, Argmax<V, Chips, I>>;

impl<H: AxisName, V: AxisName, W, B, I, Chips: M + 'static> Tree<H, V, W, B, I, Chips>
where
    W: Borrow<HbmTensor<bf16, Chips, m![V, H]>>,
    B: Borrow<HbmTensor<f32, Chips, m![V]>>,
    I: Borrow<HbmTensor<i32, Chips, m![V]>>,
{
    /// This head with its bias and indices written in data memory.
    pub(crate) fn to_dm(&self, device: &mut Device) -> InDm<'_, H, V, Chips> {
        let columns = ToDm::<H>(PhantomData);
        Greedy::new(
            Affine::new(
                self.head.weight.borrow(),
                columns.forward(&mut *device, self.head.bias.borrow()),
            ),
            self.argmax.to_dm(device),
        )
    }
}

/// Each row's token; every row of the envelope is projected.
impl<H: AxisName, V: AxisName, R: AxisName, Chips: M + 'static> Module<&Spread<H, R, Chips>>
    for InDm<'_, H, V, Chips>
{
    type Output = argmax::Selected<R, Chips>;

    fn forward(&self, device: &mut Device, input: &Spread<H, R, Chips>) -> Self::Output {
        let mut candidates = self.argmax.candidates::<R>();
        self.head.forward(&mut *device, (input, &mut candidates));
        self.argmax.forward(device, candidates)
    }
}

impl<H: AxisName, V: AxisName, R: AxisName, W, B, I> Module<&mut Rows<'_, bf16, H, R>>
    for Tree<H, V, W, B, I>
where
    W: Borrow<HbmTensor<bf16, Chip, m![V, H]>>,
    B: Borrow<HbmTensor<f32, Chip, m![V]>>,
    I: Borrow<HbmTensor<i32, Chip, m![V]>>,
{
    type Output = HbmTensor<i32, Chip, m![R]>;

    fn forward(&self, device: &mut Device, input: &mut Rows<'_, bf16, H, R>) -> Self::Output {
        let hidden = ToDm::<H>(PhantomData).forward(&mut *device, &*input);
        let tokens = self.to_dm(&mut *device).forward(&mut *device, &hidden);
        Store.forward(device, &tokens)
    }
}

/// A sequence classifier's score head: one FP32 row of `H` coefficients per label, at most
/// [`COLUMNS`](crate::ops::functional::linear::affine::COLUMNS) labels, whose scores are dot products plus any
/// loaded per-label bias.
#[derive(DeviceSend)]
pub struct Classifier<H: AxisName, X: Memory = Hbm>(
    pub Affine<Slice<X::Tensor<f32, m![1], m![H]>>, Slice<X::Tensor<f32, m![1], m![4]>>>,
);

impl<H: AxisName> Classifier<H> {
    /// The scores of the rows `selected` names among a launch's normalized rows `hidden`, label
    /// columns first, into the first rows of `scores`; called once the rows' last effect is issued.
    pub(crate) fn read<Capacity: AxisName>(
        &self,
        context: &mut Device,
        hidden: &HbmTensor<bf16, Chip, Blocked<H, Capacity>>,
        selected: &Selected<Capacity>,
        scores: &mut HbmTensor<f32, Chip, m![Capacity, { Symbol<affine::Columns> }]>,
    ) {
        let chosen = Live::<(), Capacity>::read(&selected.live);
        for index in 0..chosen.count::<Span>() {
            let tile = chosen.tile::<Span>(index);
            let rows = selected.span(&mut *context, hidden, tile);
            let mut span = HbmTensor::<f32, Chip, m![Span, { Symbol<affine::Columns> }]>::new();
            self.0.forward(&mut *context, (&rows, &mut span));
            span.view().to_hbm_view(
                &mut context.tdma,
                scores.view_mut().tile::<m![Capacity], { Span::SIZE }, m![
                    Capacity = { Span::SIZE } #{!} Capacity, { Symbol<affine::Columns> }
                ]>(tile.start()),
            );
        }
    }
}

/// The scores of the gathered rows, label columns first.
impl<X: MaterializableScalar + FetchCast<f32>, H: AxisName, R: AxisName>
    Module<&mut affine::Context<'_, X, H, R>> for Classifier<H>
{
    type Output = ();

    fn forward(&self, device: &mut Device, context: &mut affine::Context<'_, X, H, R>) {
        self.0.forward(device, context);
    }
}

/// A function of each row, applied to the live rows of a call one tile of up to sixteen rows a
/// trip, for a call of at least one row; result rows past the live count are unspecified.
#[derive(DeviceSend)]
pub struct RowWise<F>(pub F);

type RowTile<R> = Symbol<Tile<R, 16>>;

impl<F, D, W, R, S> Module<&mut Rows<'_, D, W, R>> for RowWise<F>
where
    D: MaterializableScalar,
    W: AxisName,
    R: AxisName,
    S: AxisName,
    F: for<'x> Module<
            &'x HbmTensor<D, Chip, m![{ RowTile<R> }, W]>,
            Output = HbmTensor<f32, Chip, m![{ RowTile<R> }, S]>,
        >,
{
    type Output = HbmTensor<f32, Chip, m![R, S]>;

    fn forward(&self, device: &mut Device, input: &mut Rows<'_, D, W, R>) -> Self::Output {
        let live = input.live();
        let tiles = live.count::<Tile<R, 16>>();
        let mut output: HbmTensor<f32, Chip, m![R, S]> = HbmTensor::new();
        let mut apply = |device: &mut Device, tile: usize| {
            let rows = gather::Copy::<W, Tile<R, 16>, D>::default()
                .forward(&mut *device, ((input.source(), live), tile));
            let result = self.0.forward(&mut *device, &rows);
            Store.forward(device, (&result, (&mut output, tile)));
        };
        // A launch has a live row, so its first tile runs outside any runtime condition, where a
        // not yet implemented function's panic still lowers.
        apply(device, 0);
        for trip in 0..const { <m![R / ({ RowTile<R> })] as M>::SIZE - 1 } {
            if trip + 1 < tiles {
                apply(device, trip + 1);
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::functional::attention::geometry::Hidden as Width;
    use crate::tensor::axis::{Eight, Rows};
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
        let input: Spread<Hidden, R> = input.to_dm(&mut device.tdma);
        head.to_dm(&mut *device)
            .forward(&mut *device, &input)
            .to_hbm(&mut device.tdma)
    }

    /// Greedy selects each row's first maximum among the checkpoint's tokens across ties and pass
    /// boundaries, never a padded row, at every row envelope, also when the compiled vocabulary
    /// pads a checkpoint that no head tiles exactly.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_first_maximum() {
        selects_first_maximum_of::<Padded, Eight>(LIVE).await;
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
