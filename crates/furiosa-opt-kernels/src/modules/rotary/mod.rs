//! Rotary position embeddings: the layers that rotate query and key heads by their positions.

pub(crate) mod group;
pub mod prefix;

use crate::Module;
use crate::functional::activation::elementwise::cast::Convert;
use crate::functional::attention::full::heads::tiles;
use crate::functional::linear::panels;
use crate::functional::linear::query::Tile;
use crate::functional::normalization::Spread;
use crate::functional::normalization::panels::{ProjectedHeads, blocked_heads, row_heads};
use crate::functional::rotary;
use crate::functional::rotary::group::{Gather, Registers, Rotated, Rotations, Tempered};
use crate::functional::rotary::normalized_heads::{Table, rotate_normalized_heads};
use crate::functional::rotary::{
    CoefficientRows, HeadSlice, HeadTile, Phases, Qkv, Rotation, RowAxis, ahead, rotate,
    rotate_heads, rotate_intra, rotate_pair, rotate_rows, rotate_vrf,
};
use crate::modules::normalization::head::DeferredHeadNorm;
use crate::primitives::hardware::layout;
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Query and key operands must share the same prefix block count; `query` supplies it.
impl<'a, Head, QueryHeads, KvHeads, R, T, Chips, QNorm, KNorm>
    Module<(
        (
            DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
            DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
        ),
        &'a Table<R, Head, Chips>,
    )> for Rotary<Head, Head, bf16, Chips>
where
    Head: AxisName,
    QueryHeads: AxisName,
    KvHeads: AxisName,
    R: AxisName,
    T: AxisName,
    Chips: M + 'static,
    QNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
    KNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
{
    type Output = (
        Live<HbmTensor<bf16, Chips, m![R, QueryHeads, Head]>, R, T>,
        Live<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), table): (
            (
                DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
                DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
            ),
            &'a Table<R, Head, Chips>,
        ),
    ) -> Self::Output {
        let work = query.work();
        let mut rotated_q = HbmTensor::<bf16, Chips, m![R, QueryHeads, Head]>::new();
        let mut rotated_k = HbmTensor::<bf16, Chips, m![R, KvHeads, Head]>::new();
        for panel in 0..work.blocks() {
            let q = blocked_heads(device, query.norm(), query.value(), panel);
            let k = row_heads(device, key.norm(), key.value(), panel);
            let rotation = Rotation {
                low: panels::read::<R, T, _, _, _>(&table.0, panel),
                high: panels::read::<R, T, _, _, _>(&table.1, panel),
            };
            let q = rotate_normalized_heads(device, &q, &rotation);
            let k = rotate_normalized_heads(device, &k, &rotation);
            panels::write_heads::<R, T, _, QueryHeads, Head>(device, &mut rotated_q, panel, &q);
            panels::write_heads::<R, T, _, KvHeads, Head>(device, &mut rotated_k, panel, &k);
        }
        (work.with(rotated_q), work.with(rotated_k))
    }
}

/// Rotate the first Rotated/2 pairs across the two Head/2 halves by each row's rotation; `D` is
/// the element type of the rotated key output.
#[derive(DeviceSend, Transfer)]
pub struct Rotary<Head: AxisName, Rotated: AxisName = Head, D: Scalar = bf16, Chips: M = Chip>(
    pub PhantomData<(Head, Rotated, D, Chips)>,
);

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Rotary<Head, Rotated, D, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Dimension permutation that places each rotated pair across the two head halves.
    pub const fn paired(dim: usize) -> usize {
        let (head, rotated) = (Head::SIZE, Rotated::SIZE);
        let (half, pair, rest) = (head / 2, rotated / 2, (head - rotated) / 2);
        if dim < pair {
            dim
        } else if dim < rotated {
            dim - pair + half
        } else if dim < rotated + rest {
            dim - rotated + pair
        } else {
            dim - rotated - rest + half + pair
        }
    }
}

impl<Head: AxisName, Chips: M> Rotary<Head, Head, bf16, Chips> {
    /// Write rotated Q/K into caller-owned HBM storage. Only tiles intersecting the live
    /// interval are written; all other rows retain their bytes. The edge-padding contract
    /// is the same as the HBM Live `Module` implementation. Input tiles and their coefficient
    /// tables prefetch together.
    pub fn write_live<Width: AxisName, R: AxisName>(
        &self,
        device: &mut Device,
        (input, rotation): (
            Live<
                (
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                ),
                R,
            >,
            &Rotation<Head, Chips, R>,
        ),
        output: (
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
        ),
    ) -> Live<(), R> {
        ahead::write_live(device, (input, rotation), output)
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Default
    for Rotary<Head, Rotated, D, Chips>
{
    fn default() -> Self {
        Self::new()
    }
}

#[derive(DeviceSend)]
pub struct Adjacent<Head>(pub PhantomData<Head>);

impl<Head> Default for Adjacent<Head> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Independent coordinate axes occupy consecutive pairs of rotary channels.
#[derive(DeviceSend)]
pub struct Axial<Head, First, Second, Third> {
    pub theta: HbmTensor<f32, m![1], m![1]>,
    pub dimensions: PhantomData<(Head, First, Second, Third)>,
}

/// Inverse frequencies and amplitude are parameters; positions produce device cosine/sine.
#[derive(DeviceSend)]
pub struct Frequencies<Head: AxisName> {
    pub inverse: HbmTensor<f32, m![1], m![Head / 2]>,
    pub amplitude: HbmTensor<f32, m![1], m![1]>,
}

/// Half-split rotary pairs with a load-time frequency spectrum.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SplitHalf<Head: AxisName, Frequency = HbmTensor<f32, m![1], m![Head / 2]>> {
    pub frequency: Frequency,
    pub head: PhantomData<Head>,
}

impl<'q, 'k, Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    crate::Module<(
        (
            &'q HbmTensor<bf16, Chips, m![R, Width]>,
            &'k HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, Width]>,
        HbmTensor<bf16, Chips, m![R, Width]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                &'q HbmTensor<bf16, Chips, m![R, Width]>,
                &'k HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        (
            rotate_heads::<Width, R, Head, Chips, _, _>(device, query, rotation),
            rotate_heads::<Width, R, Head, Chips, _, _>(device, key, rotation),
        )
    }
}

impl<'q, 'k, Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    crate::Module<(
        (
            &'q tiles::Major<R, Width, Head, Chips>,
            &'k tiles::Major<R, Width, Head, Chips>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        tiles::Major<R, Width, Head, Chips>,
        tiles::Major<R, Width, Head, Chips>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                &'q tiles::Major<R, Width, Head, Chips>,
                &'k tiles::Major<R, Width, Head, Chips>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        (
            rotate_heads::<Width, R, Head, Chips, _, _>(device, query, rotation),
            rotate_heads::<Width, R, Head, Chips, _, _>(device, key, rotation),
        )
    }
}

/// Rotate the HBM query/key tiles intersecting one shared live interval.
///
/// Partial edge tiles must also be initialized in both inputs. The row tile has
/// `2 * (256 / next_power_of_two((Width / Head) / kept)) * depth` rows, where
/// `kept = max(1, 256 / Head)` and `depth` is 8 for heads at most 64 wide, otherwise 4.
/// The returned interval remains exactly the input interval; aligned intervals touch no
/// surrounding rows. Empty work reads neither tensors nor coefficient tables.
impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    crate::Module<(
        Live<
            (
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            R,
        >,
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = Live<
        (
            HbmTensor<bf16, Chips, m![R, Width]>,
            HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        R,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation): (
            Live<
                (
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                ),
                R,
            >,
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        let (mut query, mut key) = (HbmTensor::new(), HbmTensor::new());
        self.write_live(device, (input, rotation), (&mut query, &mut key))
            .with((query, key))
    }
}

impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    crate::Module<(
        &(
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, Width]>,
        HbmTensor<bf16, Chips, m![R, Width]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (rows, rotation): (
            &(
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotate_pair::<Width, R, Head, Chips, _, _>(device, *rows, rotation)
    }
}

impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    crate::Module<(
        &(
            &tiles::Major<R, Width, Head, Chips>,
            &tiles::Major<R, Width, Head, Chips>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        tiles::Major<R, Width, Head, Chips>,
        tiles::Major<R, Width, Head, Chips>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (rows, rotation): (
            &(
                &tiles::Major<R, Width, Head, Chips>,
                &tiles::Major<R, Width, Head, Chips>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotate_pair::<Width, R, Head, Chips, _, _>(device, *rows, rotation)
    }
}

impl<
    Head: AxisName,
    Rotated: AxisName,
    Q: M,
    K: M,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chip: M,
>
    crate::Module<(
        (
            HbmTensor<bf16, Chip, m![{ Q }, Head]>,
            HbmTensor<bf16, Chip, m![{ K }, Head]>,
        ),
        &Rotation<Rotated, Chip>,
    )> for Rotary<Head, Rotated, D, Chip>
where
    Convert<D>: Module<HeadTile<K, Head, bf16, Chip>, Output = HeadTile<K, Head, D, Chip>>,
{
    type Output = (
        HbmTensor<bf16, Chip, m![{ Q }, Head]>,
        HbmTensor<D, Chip, m![{ K }, Head]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                HbmTensor<bf16, Chip, m![{ Q }, Head]>,
                HbmTensor<bf16, Chip, m![{ K }, Head]>,
            ),
            &Rotation<Rotated, Chip>,
        ),
    ) -> Self::Output {
        (
            rotate_rows::<_, _, _, Q, bf16>(device, query, rotation),
            rotate_rows::<_, _, _, K, D>(device, key, rotation),
        )
    }
}

impl<Head: AxisName, W: AxisName, R: AxisName> crate::Module<(Qkv<W, R>, &Phases<R, Head>)>
    for Adjacent<Head>
{
    type Output = Qkv<W, R>;

    fn forward(&self, _: &mut Device, _: (Qkv<W, R>, &Phases<R, Head>)) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE % 2 == 0 && W::SIZE % Head::SIZE == 0) };
        todo!(
            "NPU adjacent-pair query/key rotation using caller-supplied cosine and sine per token"
        )
    }
}

impl<Head: AxisName, First: AxisName, Second: AxisName, Third: AxisName, R: AxisName>
    crate::Module<&HbmTensor<f32, m![1], m![R, 3]>> for Axial<Head, First, Second, Third>
{
    type Output = Phases<R, Head>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![R, 3]>) -> Self::Output {
        const {
            assert!(
                Head::SIZE == First::SIZE + Second::SIZE + Third::SIZE
                    && First::SIZE % 2 == 0
                    && Second::SIZE % 2 == 0
                    && Third::SIZE % 2 == 0
            );
        }
        todo!(
            "NPU cos/sin of coordinate * theta^(-2*pair/axis_width), concatenated in coordinate order"
        )
    }
}

impl<Head: AxisName, R: AxisName> crate::Module<&HbmTensor<i32, m![1], m![R]>>
    for Frequencies<Head>
{
    type Output = Phases<R, Head>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, m![1], m![R]>) -> Self::Output {
        todo!("NPU amplitude * (cos, sin)(position * inverse frequency) for every position")
    }
}

impl<Head: AxisName, Q: AxisName, K: AxisName>
    crate::Module<(
        &HbmTensor<bf16, m![1], m![Q, Head]>,
        &HbmTensor<bf16, m![1], m![K, Head]>,
        &Phases<layout::Single, Head>,
    )> for Adjacent<Head>
{
    type Output = (
        HbmTensor<bf16, m![1], m![Q, Head]>,
        HbmTensor<bf16, m![1], m![K, Head]>,
    );

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<bf16, m![1], m![Q, Head]>,
            &HbmTensor<bf16, m![1], m![K, Head]>,
            &Phases<layout::Single, Head>,
        ),
    ) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE.is_multiple_of(2)) };
        todo!("NPU adjacent-pair rotary transform, sharing one position across query and key heads")
    }
}

impl<D: Scalar, Head: AxisName, Q: AxisName, K: AxisName, R: AxisName>
    crate::Module<(
        (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>),
        &HbmTensor<i32, m![1], m![R]>,
    )> for SplitHalf<Head>
{
    type Output = (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>);

    fn forward(
        &self,
        _: &mut Device,
        _: (Self::Output, &HbmTensor<i32, m![1], m![R]>),
    ) -> Self::Output {
        const {
            assert!(
                Head::SIZE > 0
                    && Head::SIZE % 2 == 0
                    && Q::SIZE % Head::SIZE == 0
                    && K::SIZE % Head::SIZE == 0
            );
        }
        todo!(
            "NPU half-split per-head rotary: angle=position*frequency, FP32 sine/cosine and products, source-dtype output"
        )
    }
}

impl<Head: AxisName, Half: AxisName, Local: M, C: M, P: M>
    Module<&DmTensor<bf16, Chip, C, P, m![{ Local }, Tile % 8, Head]>>
    for SplitHalf<Head, Registers<C, P, Half>>
{
    type Output = Rotated<C, P, Local, Half>;

    fn forward(
        &self,
        device: &mut Device,
        normalized: &DmTensor<bf16, Chip, C, P, m![{ Local }, Tile % 8, Head]>,
    ) -> Self::Output {
        rotary::group::turn(device, normalized, &self.frequency)
    }
}

impl<Head: AxisName, Half: AxisName, Local: M, C: M, P: M>
    Module<(
        &DmTensor<bf16, Chip, C, P, m![{ Local }, Tile % 8, Head]>,
        &SplitHalf<Head, Registers<C, P, Half>>,
    )> for Rotary<Head>
{
    type Output = Rotated<C, P, Local, Half>;

    fn forward(
        &self,
        device: &mut Device,
        (normalized, rotation): (
            &DmTensor<bf16, Chip, C, P, m![{ Local }, Tile % 8, Head]>,
            &SplitHalf<Head, Registers<C, P, Half>>,
        ),
    ) -> Self::Output {
        rotation.forward(device, normalized)
    }
}

impl<Position: AxisName, R: AxisName> Module<&HbmTensor<i32, Chip, m![R]>> for Tempered<Position> {
    type Output = HbmTensor<i32, Chip, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        positions: &HbmTensor<i32, Chip, m![R]>,
    ) -> Self::Output {
        rotary::group::temper::<Position, R>(device, positions)
    }
}

impl<Head: AxisName, Half: AxisName, All: AxisName, S: AxisName, F: Rotations<Half = Half>>
    Module<Gather<'_, All, S, Half>> for SplitHalf<Head, F>
{
    type Output = ();

    fn forward(&self, device: &mut Device, input: Gather<'_, All, S, Half>) {
        rotary::group::gather::<Head, Half, All, S, F>(device, input, &self.frequency)
    }
}

impl<'a, 'b, Head: AxisName, Chips: M, C: M, S: M, RowElem: RowAxis, R: AxisName>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                RowElem::Tile::SIZE == R::SIZE,
                "intra-slice Rotary row count must match Rotation rows"
            );
        }
        rotate_intra(device, input, &rotation.low, &rotation.high, 0)
    }
}

impl<'a, 'b, Head: AxisName, Chips: M, C: M, S: M, RowElem: RowAxis, Cap: AxisName>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b Rotation<Head, Chips, Cap>,
        usize,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation, index): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b Rotation<Head, Chips, Cap>,
            usize,
        ),
    ) -> Self::Output {
        let tile = index % const { Cap::SIZE / RowElem::Tile::SIZE };
        rotate_intra(device, input, &rotation.low, &rotation.high, tile)
    }
}

impl<'a, 'b, 'c, Head: AxisName, Chips: M, C: M, CCoeff: M, S: M, SCoeff: M, RowElem: RowAxis>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        &'c DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
            &'c DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        ),
    ) -> Self::Output {
        let (input, low, high) = args;
        rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, input, low, high)
    }
}

impl<'a, 'b, 'c, Head: AxisName, Chips: M, C: M, S: M, RowElem: RowAxis, Cap: AxisName>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b CoefficientRows<Cap, Head, Chips>,
        &'c CoefficientRows<Cap, Head, Chips>,
        usize,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, low, high, index): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b CoefficientRows<Cap, Head, Chips>,
            &'c CoefficientRows<Cap, Head, Chips>,
            usize,
        ),
    ) -> Self::Output {
        let tile = index % const { Cap::SIZE / RowElem::Tile::SIZE };
        rotate_intra(device, input, low, high, tile)
    }
}

impl<
    'a,
    'b,
    Head: AxisName,
    Chips: M,
    C: M,
    S: HeadSlice<Head, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
    R: AxisName,
>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>,
        &'b Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>,
            &'b Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotary::rotate_parts(device, input, rotation)
    }
}

impl<
    'a,
    'b,
    'c,
    Head: AxisName,
    Rotated: AxisName,
    Chips: M,
    C: M,
    S: M,
    Elem: M + 'static,
    VrfE: M + 'static,
>
    crate::Module<(
        &'a DmTensor<bf16, Chips, C, S, Elem>,
        &'b VrfTensor<f32, Chips, C, S, VrfE>,
        &'c VrfTensor<f32, Chips, C, S, VrfE>,
    )> for Rotary<Head, Rotated, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'a DmTensor<bf16, Chips, C, S, Elem>,
            &'b VrfTensor<f32, Chips, C, S, VrfE>,
            &'c VrfTensor<f32, Chips, C, S, VrfE>,
        ),
    ) -> Self::Output {
        let (input, low, high) = args;
        type Rows<E, H> = m![{ E } / H];
        const {
            let (rows, tail) = Elem::CONST
                .try_split_tail(Head::SIZE)
                .expect("a whole tail");
            assert!(
                tail.eq(Symbol::<Head>::CONST),
                "VRF Rotary input must end with Head axis"
            );
            assert!(
                Elem::CONST.eq(rows.concat(Symbol::<Head>::CONST)),
                "VRF Rotary input must factor cleanly into [Rows, Head]"
            );
        }
        let view = input
            .view()
            .relabel::<Chips, C, S, m![{ Rows<Elem, Head> }, Head]>();
        let out = rotate_vrf::<{ Tu::Main }, Head, Rotated, _, _, _, Rows<Elem, Head>, VrfE>(
            device, view, low, high,
        );
        out.relabel()
    }
}
