//! The merge of a row's items: a job a row, eight jobs a tile on 32 slices each, two inputs a
//! slice, the inputs in ascending segment order.
//!
//! - Inputs are the items' f32 outputs `o` and log-sum-exps `lse`; a job takes
//!   `sum(e^(lse - top) o) / (sum(e^(lse - top)) + 1e-6)`, `top` its largest `lse`, reduced in
//!   pairs and then over its 32 slices, and rounds it into its row once.
//! - A row of one item has no inputs and writes the spare row: its wave wrote its row.

use super::*;
use crate::Module;
use crate::functional::attention::softmax::merge::merge;
use crate::primitives::{
    Keyed, Lengths, Map, Transport, ZipWith, contramap, flat_map, map, zip_with,
};

/// A value a flit on slices `Slices`, `T` steps of them.
type Values<Slices, T, Chips = Chip> = DmTensor<i32, Chips, m![1 # 2], Slices, m![{ T }, 1 # 8]>;
/// One value a job, or a job's input, every job on every slice.
type Jobs<T, Chips = Chip> = Values<m![1 # 256], T, Chips>;

/// Rows `8 tile .. 8 tile + 8` of `items`, each merged from its items' `partials` and `scales`
/// into its row of `attended`.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    Chips: M,
    Time: AxisName,
>
    Module<(
        &Wide<KvHeads, Head, Waves, Chips, Time>,
        (
            &HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Head]>,
            &HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Lane]>,
        ),
        usize,
        HbmTensorViewMut<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    )> for Attention<KvHeads, Groups, Head>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (items, (partials, scales), tile, attended): (
            &Wide<KvHeads, Head, Waves, Chips, Time>,
            (
                &HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Head]>,
                &HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Lane]>,
            ),
            usize,
            HbmTensorViewMut<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
        ),
    ) {
        let mut rows =
            |table: &HbmTensor<i32, Chips, m![Decodes, 1 # 8]>| -> Jobs<m![Eight], Chips> {
                // SAFETY: a tile's eight rows of a table nothing writes once derived.
                let rows: HbmTensor<i32, Chips, m![Eight, 1 # 8]> = unsafe {
                    let tile = table
                        .view()
                        .tile::<m![Decodes], 8, m![Decodes = 8 # Decodes, 1 # 8]>(8 * tile);
                    tile.reshape::<Chips, m![Eight # Decodes, 1 # 8]>().alias()
                };
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(context, &rows)
            };
        let jobs = &items.jobs;
        let (firsts, counts, indices) = (rows(&jobs.firsts), rows(&jobs.counts), rows(&jobs.rows));
        // A job's inputs: its row's items when it has two or more; else it writes the spare row.
        let merging = map(
            context,
            Map::<Jobs<m![Eight], Chips>>::words(|x| x.add(-1).max(0).min(1)),
            counts.view(),
        );
        let operand = |context: &mut Device,
                       input: &Jobs<m![Eight], Chips>|
         -> VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![Eight, 1 # 8]> {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                input.view(),
            )
        };
        let merging = operand(context, &merging);
        let inputs = zip_with(
            context,
            ZipWith::<Jobs<m![Eight], Chips>>::words(|x, merging| x.mul(merging)),
            (counts.view(), &merging),
        );
        let width = const { (<m![KvHeads, Groups, Head]>::SIZE * size_of::<bf16>()) as i32 };
        let spare = const { ((Rows::SIZE - 1) * <m![KvHeads, Groups, Head]>::SIZE * 2) as i32 };
        let targets = map(
            context,
            Map::<Jobs<m![Eight], Chips>>::words(|x| x.mul(width).add(-spare)),
            indices.view(),
        );
        let targets = zip_with(
            context,
            ZipWith::<Jobs<m![Eight], Chips>>::words(|x, merging| x.mul(merging).add(spare)),
            (targets.view(), &merging),
        );
        let (firsts, limits) = (operand(context, &firsts), operand(context, &inputs));
        // Input `q` of job `j`: its row's item `first + q`, live while `q` is below its inputs.
        let ordinals = contramap::<Jobs<m![Eight, Input], Chips>, { Transport::Tdma }, (), _>(
            context,
            &jobs.inputs,
        );
        let slots = zip_with(
            context,
            ZipWith::<Jobs<m![Eight, Input], Chips>>::words(|x, firsts| x.add(firsts)),
            (ordinals.view(), &firsts),
        );
        let live = zip_with(
            context,
            ZipWith::<Jobs<m![Eight, Input], Chips>>::words(|x, limits| x.sub(limits).shr1(31)),
            (ordinals.view(), &limits),
        );
        // Each job input's slot as a byte offset, `size` bytes a slot.
        let bytes = |context: &mut Device, size: i32| -> HbmTensor<i32, Chips, m![Eight, Input]> {
            let bytes = map(
                context,
                Map::<Jobs<m![Eight, Input], Chips>>::words(move |x| x.mul(size)),
                slots.view(),
            );
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(context, &bytes)
        };
        let pieces = bytes(context, Packing::partial_stride::<KvHeads, Groups, Head>());
        let parts = bytes(context, Packing::scale_stride::<KvHeads, Groups>());
        let inputs = contramap::<HbmTensor<i32, Chips, m![Eight]>, { Transport::Tdma }, (), _>(
            context, &inputs,
        );
        let targets = contramap::<HbmTensor<i32, Chips, m![Eight]>, { Transport::Tdma }, (), _>(
            context, &targets,
        );
        let live = contramap::<HbmTensor<i32, Chips, m![Eight, Input]>, { Transport::Tdma }, (), _>(
            context, &live,
        );
        let live = contramap::<
            DmTensor<i32, Chips, Self::ItemCluster, m![Eight, Input / 2], m![Input % 2]>,
            { Transport::Tdma },
            (),
            _,
        >(context, &live);
        let pieces = flat_map::<
            Self::MergeDm<
                Input,
                m![Input % 2, KvHeads % ({ Local<KvHeads> }), Groups, Head],
                Chips,
            >,
            Keyed<m![Columns], m![KvHeads, Groups, Head]>,
            _,
        >(
            context,
            (partials, &pieces, Lengths::<m![Input], _>::new(&inputs, 0)),
        );
        let terms = flat_map::<
            Self::MergeDm<
                Input,
                m![Input % 2, KvHeads % ({ Local<KvHeads> }), Groups, Lane],
                Chips,
            >,
            Keyed<m![Columns], m![KvHeads, Groups, Lane]>,
            _,
        >(
            context,
            (scales, &parts, Lengths::<m![Input], _>::new(&inputs, 0)),
        );
        // SAFETY: a stored register's first lane is its value, the rest padding.
        let terms: Self::MergeDm<
            Input,
            m![Input % 2, KvHeads % ({ Local<KvHeads> }), Groups, 1 # 8],
            Chips,
        > = unsafe { terms.reshape() };
        let tags: VrfTensor<
            i4,
            Chips,
            Self::ItemCluster,
            m![Eight, Input / 2],
            m![Input % 2, KvHeads % ({ Local<KvHeads> }), Groups, 1 # 8],
        > = map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            live.view(),
        );
        // A slot past a job's inputs is unspecified: its term is negative infinity.
        let terms: Self::MergeDm<
            Input,
            m![Input % 2, KvHeads % ({ Local<KvHeads> }), Groups, 1 # 8],
            Chips,
        > = zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, tags| {
                x.tagged(tags)
                    .and(Branched::imm(ADMITTED, 0.0f32))
                    .plus(Branched::imm(ADMITTED, f32::NEG_INFINITY))
            }),
            (terms.view(), &tags),
        );
        // Each of a job's 32 slices adds its part of the epsilon, so it is added once.
        let merged: DmTensor<
            bf16,
            Chips,
            Self::ItemCluster,
            m![Eight, 1 # 32],
            m![KvHeads % ({ Local<KvHeads> }), Groups, Head],
        > = merge::<
            Input,
            m![Input % 2],
            m![KvHeads % ({ Local<KvHeads> }), Groups],
            m![Head],
            m![Eight, 32],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(context, (pieces.view(), terms.view()), 1e-6f32 / 32.0);
        // A tile's jobs write distinct rows, or the spare row with any bytes.
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Rows], m![KvHeads, Groups, Head]>, _>(
            context,
            (attended, &targets, merged.view()),
        );
    }
}
