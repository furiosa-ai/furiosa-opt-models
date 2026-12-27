//! Wan 2.1 and 2.2 text-to-video's feed-forward residual: the modulated LayerNorm, the tanh GELU
//! feed-forward and its gate, over the rows one chip holds.
//!
//! - Each chip holds both matrices and runs its own rows, so the entrypoint is one chip's.
//! - Every tile of 64 rows runs up before the first runs down: data memory holds one matrix.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::NewGelu;
use crate::ops::functional::activation::elementwise::arithmetic::ScaleAdd;
use crate::ops::functional::linear::dot::rows::{FillRows, ProjectRows, RowRegister};
use crate::ops::functional::normalization::Standardize;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Main, Sub, Target, Tdma};
use crate::tensor::parallel::Chip;

axes![
    Hidden = 5120,
    Expanded = 13824,
    Tokens = 512,
    Tile = 64,
    Vectors = 3
];

const EPSILON: usize = 1e-6_f32.to_bits() as usize;
const TILES: usize = Tokens::SIZE / Tile::SIZE;

type Dm<D, C, S, E> = DmTensor<D, Chip, C, S, E>;
type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;

pub type RowsHbm = HbmTensor<bf16, Chip, m![Tokens, Hidden]>;
type InterHbm = HbmTensor<bf16, Chip, m![Tokens, Expanded]>;
/// The step's shift, its scale plus one, and its gate.
pub type StepHbm = HbmTensor<f32, Chip, m![Vectors, Hidden]>;

/// Both clusters hold each row, and a slice 160 features of eight rows.
type Copies = m![2];
type NormSlice = m![Tile / 8, Hidden / 160];
type NormDm = Dm<bf16, Copies, NormSlice, m![Tile % 8, Hidden % 160]>;
type StepDm = Dm<f32, Copies, NormSlice, m![Hidden % 160]>;
type StepVrf = Vrf<Copies, NormSlice, m![Hidden % 160]>;

/// A cluster projects half the outputs, eight groups of them by 32 groups of inputs.
type ClUp = m![Expanded / 6912];
type UpSlice = m![Expanded % 6912 / 864, Hidden / 160];
type UpDm = Dm<bf16, ClUp, UpSlice, m![Tile / 8, Tile % 8, Hidden % 160]>;
type UpRegister = RowRegister<Chip, ClUp, UpSlice, m![Tile % 8], m![Tile / 8], Hidden, m![160]>;
type UpWeightDm = Dm<bf16, ClUp, UpSlice, m![Expanded % 864, Hidden % 160]>;
type UpBiasDm = Dm<f32, ClUp, UpSlice, m![Expanded % 864]>;
type UpBiasVrf = Vrf<ClUp, UpSlice, m![Expanded % 864]>;
type InterDm = Dm<
    bf16,
    ClUp,
    m![Expanded % 6912 / 864, Expanded % 864 / 216, Tile / 8],
    m![Tile % 8, Expanded % 216],
>;

type ClDown = m![Hidden / 2560];
type DownSlice = m![Hidden % 2560 / 320, Expanded / 432];
type DownDm = Dm<bf16, ClDown, DownSlice, m![Tile / 32, Tile % 32 / 8, Tile % 8, Expanded % 432]>;
type DownRegister =
    RowRegister<Chip, ClDown, DownSlice, m![Tile % 8], m![Tile % 32 / 8], Expanded, m![432]>;
type DownWeightDm = Dm<bf16, ClDown, DownSlice, m![Hidden % 320, Expanded % 432]>;
type DownBiasDm = Dm<f32, ClDown, DownSlice, m![Hidden % 320]>;
type DownBiasVrf = Vrf<ClDown, DownSlice, m![Hidden % 320]>;
type SumSlice = m![Hidden % 2560 / 320, Hidden % 320 / 40, Tile % 32 / 8];
type SumDm = Dm<bf16, ClDown, SumSlice, m![Tile / 32, Tile % 8, Hidden % 40]>;
type GateDm = Dm<f32, ClDown, SumSlice, m![Hidden % 40]>;
type GateVrf = Vrf<ClDown, SumSlice, m![Hidden % 40]>;

/// The two projections. Each bias is held over 32, the input groups its output sums.
#[derive(DeviceSend)]
pub struct FeedForward {
    pub up: HbmTensor<bf16, Chip, m![Expanded, Hidden]>,
    pub up_bias: HbmTensor<f32, Chip, m![Expanded]>,
    pub down: HbmTensor<bf16, Chip, m![Hidden, Expanded]>,
    pub down_bias: HbmTensor<f32, Chip, m![Hidden]>,
}

/// `rows + gate * down(gelu(up(norm(rows) * gain + shift)))`.
#[device(chip = 1)]
pub fn feed_forward(
    device: &mut Device,
    weights: &FeedForward,
    rows: &RowsHbm,
    step: &StepHbm,
) -> RowsHbm {
    let shift = Contramap::<StepDm, Tdma>::new().forward(device, (step, 0));
    let gain = Contramap::<StepDm, Tdma>::new().forward(device, (step, 1));
    let up: UpWeightDm = Contramap::<UpWeightDm, Tdma>::new().forward(device, &weights.up);
    let up_bias = Contramap::<UpBiasDm, Tdma>::new().forward(device, &weights.up_bias);
    let mut normed = RowsHbm::new();
    let mut inter = InterHbm::new();
    for tile in 0..TILES {
        let input = Contramap::<NormDm, Tdma>::new().forward(device, (rows, tile));
        let shift = Contramap::<StepVrf, Direct<Sub>>::new().forward(device, &shift);
        let gain = Contramap::<StepVrf, Direct<Sub>>::new().forward(device, &gain);
        let output = Standardize::<Hidden, EPSILON>::new().forward(device, (&input, &gain, &shift));
        normed = Contramap::<RowsHbm, Tdma>::new().forward(device, (normed, tile, &output));
        let act = Contramap::<UpDm, Tdma>::new().forward(device, (&normed, tile));
        let register = FillRows::<UpRegister>::new().forward(device, act.view());
        let bias = Contramap::<UpBiasVrf, Direct<Sub>>::new().forward(device, &up_bias);
        let mut expanded = InterDm::new();
        ProjectRows::<216>::new().forward(device, (&register, &up, &bias, expanded.view_mut()));
        let active = Target::<NewGelu, InterDm, Direct<Main>>::default().forward(device, &expanded);
        inter = Contramap::<InterHbm, Tdma>::new().forward(device, (inter, tile, &active));
    }
    drop(up);
    let down: DownWeightDm = Contramap::<DownWeightDm, Tdma>::new().forward(device, &weights.down);
    let down_bias = Contramap::<DownBiasDm, Tdma>::new().forward(device, &weights.down_bias);
    let gate = Contramap::<GateDm, Tdma>::new().forward(device, (step, 2));
    let mut output = RowsHbm::new();
    for tile in 0..TILES {
        let act = Contramap::<DownDm, Tdma>::new().forward(device, (&inter, tile));
        let base = Contramap::<SumDm, Tdma>::new().forward(device, (rows, tile));
        let mut branch = SumDm::new();
        #[unroll]
        for half in 0..2 {
            let part = act.view().tile::<m![Tile / 32], 1, m![
                Tile / 32 = 1 # 2,
                Tile % 32 / 8,
                Tile % 8,
                Expanded % 432
            ]>(half);
            let register = FillRows::<DownRegister>::new().forward(device, part);
            let bias = Contramap::<DownBiasVrf, Direct<Sub>>::new().forward(device, &down_bias);
            let into = branch.view_mut().tile::<m![Tile / 32], 1, m![
                Tile / 32 = 1 #{!} 2,
                Tile % 8,
                Hidden % 40
            ]>(half);
            ProjectRows::<40>::new().forward(device, (&register, &down, &bias, into));
        }
        let gate = Contramap::<GateVrf, Direct<Sub>>::new().forward(device, &gate);
        let sum = Target::<ScaleAdd, SumDm, Direct<Main>>::default()
            .forward(device, (&branch, &gate, &base));
        output = Contramap::<RowsHbm, Tdma>::new().forward(device, (output, tile, &sum));
    }
    output
}
