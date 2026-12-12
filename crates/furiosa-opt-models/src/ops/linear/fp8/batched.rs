//! Row-major FP8 and BF16 activation tensor aliases.

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

/// Row-major FP8 activation matrix `[Rows, Width]`.
pub type Fp8Rows<Rows, Width, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![Rows, Width]>;

/// Row-major BF16 activation matrix `[Rows, Width]`.
pub type Bf16Rows<Rows, Width, Chips = Chip> = HbmTensor<bf16, Chips, m![Rows, Width]>;
