//! BF16 rows by E4M3 codes under one scale an output, the codes multiplied as they stream.
//!
//! - A slice's FP32 sum takes its output's scale before the slices add up, so no coefficient
//!   rounds; the output rounds once.
//! - The codes stream at the rate of BF16 weights, so a pass takes what one over restored weights
//!   does, and nothing restores them.

use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::hardware::ve::{Looked, Packets, Turned};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_std::prelude::*;

/// `Out` outputs of `In` inputs in each slice, and one scale an output beside them.
pub(crate) type Tile<X, C, S, Out, In> = Scaled<
    DmTensor<f8e4m3, X, C, S, Pair<Out, In>>,
    DmTensor<f32, X, C, S, Pair<Out, m![1 # 8]>>,
    { Quantization::Fp8Channel },
>;

/// `rows * (codes * scales)`: row groups `Group` of `Lane` rows by the outputs of their slices,
/// which add up into the slices `To`.
#[inline]
pub(crate) fn contract_channels<X, C, S, To, Lane, Group, Out, In>(
    device: &mut Device,
    rows: &TrfTensor<bf16, X, C, S, Lane, Pair<Group, In>>,
    weight: &Tile<X, C, S, Out, In>,
) -> DmTensor<bf16, X, C, To, Pair<Lane, Out>>
where
    X: M,
    C: M,
    S: M,
    To: M,
    Lane: M,
    Group: M,
    Out: M + 'static,
    In: M + 'static,
{
    const {
        assert!(
            Out::SIZE * 8 * size_of::<f32>() <= VRF - 1024,
            "the scales of a slice's outputs fit the register beside its cache"
        );
    }
    let scales: VrfTensor<f32, X, C, S, Pair<Out, m![1 # 8]>> =
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            &weight.scales,
        );
    contract(
        device,
        Contract::<
            DmTensor<bf16, X, C, To, Pair<Lane, Out>>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<
                    bf16,
                    Packets<
                        m![{ Out }, { In } / 16],
                        m![{ In } % 16],
                        m![{ In } % 16],
                        m![{ Out }, { In } / 32],
                        m![{ In } % 32],
                    >,
                >,
                Packets<m![{ Out }, { In } / 32, { Group }], m![{ In } % 32]>,
                Packets<m![{ Out }, { Group }], m![1]>,
                Packets<
                    m![{ Out }, { Group }],
                    Lane,
                    Turned<m![{ Out } / 4, { Lane }], m![{ Out } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .narrow()
                .mul(&scales)
                .widen()
                .reduce_slices::<{ ReduceOp::Sum }, _, Out>()
        }),
        (weight.codes.view(), rows, ()),
    )
}
