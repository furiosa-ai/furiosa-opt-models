//! Rows projected by a register of them, past which the weights stream.
//!
//! - A slice's register holds eight lanes of `Groups` row groups over one chunk of the inputs, so
//!   a weight packet of eight outputs by four inputs meets every row in turn.
//! - The slices of an input group sum their FP32 partials in the inter-slice reduction of the
//!   same command, and each output rounds to BF16 once.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::rounded::Rounded;
use crate::Module;

/// `Lane` by `Groups` rows of `In % Chunk` inputs, input quads outermost.
pub(crate) type RowRegister<X, C, S, Lane, Groups, In, Chunk> = TrfTensor<
    bf16,
    X,
    C,
    S,
    Lane,
    m![In % ({ Chunk }) / 4, { Groups } / 4, { Groups } % 4, In % 4],
>;

/// Loads a [`RowRegister`] from rows in any order of the same slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub(crate) struct FillRows<Register>(PhantomData<fn() -> Register>);

impl<Register> FillRows<Register> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, X: M, C: M, S: M, E: M, Lane: M, Groups: M, In: AxisName, Chunk: Count>
    Module<DmTensorView<'a, bf16, X, C, S, E>>
    for FillRows<RowRegister<X, C, S, Lane, Groups, In, Chunk>>
{
    type Output = RowRegister<X, C, S, Lane, Groups, In, Chunk>;

    fn forward(
        &self,
        device: &mut Device,
        rows: DmTensorView<'a, bf16, X, C, S, E>,
    ) -> Self::Output {
        device
            .sub
            .begin(rows)
            .fetch::<
                m![{ Lane }, In % ({ Chunk }) / 4, { Groups } / 4],
                m![{ Groups } % 4, In % 4],
            >()
            .collect::<
                m![{ Lane }, In % ({ Chunk }) / 4, { Groups } / 4],
                m![{ Groups } % 4, In % 4],
            >()
            .to_trf()
    }
}

/// Projects a [`RowRegister`] into `Kept` outputs a slice of `DstS` for each of its eight rows.
/// A bias, held over the count of input groups that sum, joins their partials before the rounding.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub(crate) struct ProjectRows<const KEPT: usize>;

impl<const KEPT: usize> ProjectRows<KEPT> {
    pub(crate) const fn new() -> Self {
        Self
    }
}

type Kept<const N: usize> = Broadcast<N>;
type Weight<X, C, S, Out, In, Chunk> =
    DmTensor<bf16, X, C, S, Pair<Out, Modulo<Symbol<In>, Chunk>>>;
/// The partials' stream; the outputs stay one digit until the reduction splits off the kept ones.
type Partials<Out, Groups, const KEPT: usize> = m![
    { Out } / ({ Kept<KEPT> }),
    { Out } % ({ Kept<KEPT> }) / 8,
    { Groups },
    { Out } % 8
];
type Reduced<Out, const KEPT: usize> = m![{ Out } % ({ Kept<KEPT> }) / 8, { Out } % 8];

impl<'a, const KEPT: usize, X: M, C: M, S: M, DstS: M, E: M, Lane: M, Groups: M, In, Chunk, Out: M>
    Module<(
        &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
        &'a Weight<X, C, S, Out, In, Chunk>,
        DmTensorViewMut<'a, bf16, X, C, DstS, E>,
    )> for ProjectRows<KEPT>
where
    In: AxisName,
    Chunk: Count,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (register, weight, into): (
            &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
            &'a Weight<X, C, S, Out, In, Chunk>,
            DmTensorViewMut<'a, bf16, X, C, DstS, E>,
        ),
    ) {
        let sums = partials::<KEPT, _, _, _, _, _, _, _, _>(device, register, weight)
            .vector_init()
            .vector_inter_slice_reduce::<DstS, Reduced<Out, KEPT>>(InterSliceReduceOpF32::Add)
            .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            Lane,
            m![{ Out } % ({ Kept<KEPT> }) / 4, { Lane }],
            m![{ Out } % 4],
            _,
            _,
        >(sums, into);
    }
}

impl<'a, const KEPT: usize, X: M, C: M, S: M, DstS: M, E: M, Lane: M, Groups: M, In, Chunk, Out: M>
    Module<(
        &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
        &'a Weight<X, C, S, Out, In, Chunk>,
        &'a VrfTensor<f32, X, C, S, Out>,
        DmTensorViewMut<'a, bf16, X, C, DstS, E>,
    )> for ProjectRows<KEPT>
where
    In: AxisName,
    Chunk: Count,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (register, weight, bias, into): (
            &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
            &'a Weight<X, C, S, Out, In, Chunk>,
            &'a VrfTensor<f32, X, C, S, Out>,
            DmTensorViewMut<'a, bf16, X, C, DstS, E>,
        ),
    ) {
        let sums = partials::<KEPT, _, _, _, _, _, _, _, _>(device, register, weight)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, bias)
            .vector_inter_slice_reduce::<DstS, Reduced<Out, KEPT>>(InterSliceReduceOpF32::Add)
            .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            Lane,
            m![{ Out } % ({ Kept<KEPT> }) / 4, { Lane }],
            m![{ Out } % 4],
            _,
            _,
        >(sums, into);
    }
}

/// A weight slab against one batch's lanes, `Packet` by `Q` a packet: each slice's `Rows`
/// outputs over `Inputs` inputs for each `Time` group, `Folded` ordering the sums to reduce.
pub(crate) fn packets<
    'l,
    In: AxisName,
    Rows: M,
    Inputs: M,
    Packet: M,
    Time: M,
    Folded: M,
    Lane: M,
    const Q: usize,
    C: M,
    S: M,
    E: M,
    L: M,
    T: M,
    X: M,
>(
    device: &'l mut Device,
    weight: &'l DmTensor<bf16, X, C, S, E>,
    lanes: &'l TrfTensor<bf16, X, C, S, L, T>,
) -> ContractTensor<'l, { Tu::Main }, f32, X, C, S, Folded, Lane> {
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Rows }, { Inputs }], m![{ Packet }, In % { Q }]>()
        .collect::<
            m![({ Rows }, { Inputs }), { Packet } / ({ Packet } / 2)],
            m![{ Packet } % ({ Packet } / 2), In % { Q }],
        >()
        .contract_outer::<
            m![{ Rows }, { Inputs }, { Time }],
            m![{ Packet }, In % { Q }],
            _,
            _,
            _,
        >(
            lanes,
        )
        .contract_packet::<Packet>()
        .contract_time::<m![{ Rows }, { Time }]>()
        .contract_lane::<Folded, Lane>(LaneMode::Interleaved)
}

fn partials<
    'l,
    const KEPT: usize,
    X: M,
    C: M,
    S: M,
    Lane: M,
    Groups: M,
    In: AxisName,
    Chunk: Count,
    Out: M,
>(
    device: &'l mut Device,
    register: &'l RowRegister<X, C, S, Lane, Groups, In, Chunk>,
    weight: &'l Weight<X, C, S, Out, In, Chunk>,
) -> ContractTensor<'l, { Tu::Main }, f32, X, C, S, Partials<Out, Groups, KEPT>, Lane> {
    const {
        assert!(
            Lane::SIZE == 8 && KEPT.is_multiple_of(8) && Out::SIZE.is_multiple_of(KEPT),
            "a slice keeps whole packets of eight outputs for eight rows"
        );
        assert!(
            Lane::SIZE * Groups::SIZE * Chunk::SIZE * 2 <= 32 * 1024,
            "a row register fills at most one of the two register banks"
        );
    }
    packets::<
        In,
        m![{ Out } / 8],
        m![In % ({ Chunk }) / 4],
        m![{ Out } % 8],
        Groups,
        Partials<Out, Groups, KEPT>,
        Lane,
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, weight, register)
}
