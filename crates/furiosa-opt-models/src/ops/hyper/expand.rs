//! Expanding `[Rows, Hidden]` BF16 rows into `[Rows, Streams, Hidden]` across chips.

use super::{PrefixRows, RowsDm, RowsHbm, StreamsDm, StreamsHbm, TileHeight};
use crate::load::Load;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::live::{Live, Small};
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use crate::{Module, Op};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Replicates each BF16 hidden row into `Streams` identical residual streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct StreamExpand<Streams>(PhantomData<Streams>);

impl<Streams> StreamExpand<Streams> {
    /// Constructs a stateless stream-expansion leaf.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn expand_dm_on<const U: Tu, Chips: M, Cl: M, Sl: M, Hidden: AxisName>(
        tu: &mut TuContext<U>,
        rows: DmTensorView<'_, bf16, Chips, Cl, Sl, m![Hidden]>,
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden>
    where
        Streams: AxisName,
    {
        const {
            assert!(
                is_legal_mapping::<RowsDm<Chips, Cl, Sl, Hidden>>(),
                "StreamExpand DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                is_legal_mapping::<StreamsDm<Chips, Cl, Sl, Streams, Hidden>>(),
                "StreamExpand DM output must satisfy five-level Mapping bounds"
            );
            assert!(
                Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(8),
                "StreamExpand DM requires an eight-element-aligned Hidden"
            );
        }
        tu.begin(rows)
            .fetch::<m![Streams, Hidden / 8], m![Hidden % 8]>()
            .collect::<m![Streams, Hidden / 8], m![Hidden % 8]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }

    fn full<Chips: M, Rows: AxisName, Hidden: AxisName>(
        device: &mut Device,
        rows: &RowsHbm<Chips, Rows, Hidden>,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
        #[unroll]
        for stream in 0..Streams::SIZE {
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Streams], 1, m![Rows, Streams = 1 #{!} Streams, Hidden]>(stream),
            );
        }
        output
    }

    fn tiled<Chips: M, Rows: AxisName, Hidden: AxisName>(
        device: &mut Device,
        rows: &RowsHbm<Chips, Rows, Hidden>,
        tiles: usize,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        type Th<R> = Symbol<TileHeight<R>>;

        let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
        let src = rows.view();
        for tile in 0..tiles {
            #[unroll]
            for stream in 0..Streams::SIZE {
                src.tile::<
                    m![Rows / ({ Th<Rows> })],
                    1,
                    m![Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })), Rows % ({ Th<Rows> }), Hidden],
                >(tile)
                .to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<
                            m![Rows / ({ Th<Rows> })],
                            1,
                            m![
                                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                                Rows % ({ Th<Rows> }),
                                Streams,
                                Hidden
                            ],
                        >(tile)
                        .tile::<
                            m![Streams],
                            1,
                            m![
                                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                                Rows % ({ Th<Rows> }),
                                Streams = 1 #{!} Streams,
                                Hidden
                            ],
                        >(stream),
                );
            }
        }
        output
    }
}

impl<Streams> Default for StreamExpand<Streams> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Chips: M, Cl: M, Sl: M, Streams: AxisName, Hidden: AxisName>
    !Op<&RowsDm<Chips, Cl, Sl, Hidden>> for StreamExpand<Streams>
{
}

impl<Chips: M, Cl: M, Sl: M, Streams: AxisName, Hidden: AxisName> !Op<RowsDm<Chips, Cl, Sl, Hidden>>
    for StreamExpand<Streams>
{
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&RowsDm<Chips, Cl, Sl, Hidden>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StreamExpand<Streams>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        rows: &RowsDm<Chips, Cl, Sl, Hidden>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StreamExpand on DM executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "StreamExpand on DM preserves placement and requires Transfer::Noop"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamExpand requires Quant::Inherit or Quant::Bf16"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::expand_dm_on(&mut device.sub, rows.view())
        } else {
            Self::expand_dm_on(&mut device.main, rows.view())
        }
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<RowsDm<Chips, Cl, Sl, Hidden>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StreamExpand<Streams>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        rows: RowsDm<Chips, Cl, Sl, Hidden>,
    ) -> Self::Output {
        Module::forward(self, device, method, state, &rows)
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&RowsDm<Chips, Cl, Sl, Hidden>, PlainEnvArg, &mut ()> for StreamExpand<Streams>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &RowsDm<Chips, Cl, Sl, Hidden>,
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<RowsDm<Chips, Cl, Sl, Hidden>, PlainEnvArg, &mut ()> for StreamExpand<Streams>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: RowsDm<Chips, Cl, Sl, Hidden>,
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<&RowsHbm<Chips, Rows, Hidden>> for StreamExpand<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&RowsHbm<Chips, Rows, Hidden>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        rows: &RowsHbm<Chips, Rows, Hidden>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub | Context::Tdma),
                "StreamExpand on HBM executes on Main, Sub, or Tdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StreamExpand on HBM requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamExpand requires Quant::Inherit or Quant::Bf16"
            );
        }
        Self::full(device, rows)
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&RowsHbm<Chips, Rows, Hidden>, PlainEnvArg, &mut ()> for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &RowsHbm<Chips, Rows, Hidden>,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<&Live<RowsHbm<Chips, Rows, Hidden>, Rows>> for StreamExpand<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Live<RowsHbm<Chips, Rows, Hidden>, Rows>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StreamExpand<Streams>
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        rows: &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub | Context::Tdma),
                "StreamExpand on HBM executes on Main, Sub, or Tdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StreamExpand on HBM requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamExpand requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = rows.count::<TileHeight<Rows>>();
        rows.with(Self::tiled(device, rows.value(), tiles))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&Live<RowsHbm<Chips, Rows, Hidden>, Rows>, PlainEnvArg, &mut ()>
    for StreamExpand<Streams>
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
    ) -> Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<(&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>)> for StreamExpand<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (rows, count): (&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub | Context::Tdma),
                "StreamExpand on HBM executes on Main, Sub, or Tdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StreamExpand on HBM requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamExpand requires Quant::Inherit or Quant::Bf16"
            );
        }
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) } && live <= 8 {
            type Pr = Symbol<PrefixRows<8>>;
            let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
            #[unroll]
            for stream in 0..Streams::SIZE {
                rows.view()
                    .tile::<m![Rows / ({ Pr })], 1, m![
                        Rows / ({ Pr }) = 1 # (Rows / ({ Pr })),
                        Rows % ({ Pr }),
                        Hidden
                    ]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        output
                            .view_mut()
                            .tile::<m![Rows / ({ Pr })], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams,
                                Hidden
                            ]>(0)
                            .tile::<m![Streams], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams = 1 #{!} Streams,
                                Hidden
                            ]>(stream),
                    );
            }
            output
        } else if const { Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) } && live <= 16 {
            type Pr = Symbol<PrefixRows<16>>;
            let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
            #[unroll]
            for stream in 0..Streams::SIZE {
                rows.view()
                    .tile::<m![Rows / ({ Pr })], 1, m![
                        Rows / ({ Pr }) = 1 # (Rows / ({ Pr })),
                        Rows % ({ Pr }),
                        Hidden
                    ]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        output
                            .view_mut()
                            .tile::<m![Rows / ({ Pr })], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams,
                                Hidden
                            ]>(0)
                            .tile::<m![Streams], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams = 1 #{!} Streams,
                                Hidden
                            ]>(stream),
                    );
            }
            output
        } else {
            let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
            if tiles == const { Rows::SIZE / TileHeight::<Rows>::SIZE } {
                Self::full(device, rows)
            } else {
                Self::tiled(device, rows, tiles)
            }
        }
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<(&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>), PlainEnvArg, &mut ()>
    for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, P: AxisName, Streams: AxisName, Hidden: AxisName>
    Op<(&RowsHbm<Chips, Rows, Hidden>, PhantomData<P>)> for StreamExpand<Streams>
{
    type Output = Small<StreamsHbm<Chips, P, Streams, Hidden>>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, _): (&RowsHbm<Chips, Rows, Hidden>, PhantomData<P>),
    ) -> Self::Output {
        const {
            assert!(P::SIZE <= Rows::SIZE);
        }
        // SAFETY: aliasing outer `Rows` as `P # Rows` then `P` views the first `P` contiguous rows.
        let compact: RowsHbm<Chips, P, Hidden> = unsafe {
            let pad: HbmTensor<bf16, Chips, m![P # Rows, Hidden]> = rows.view().alias();
            pad.view().alias()
        };
        Small(Module::forward(self, device, (), &mut (), &compact))
    }
}
