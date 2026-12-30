//! A head norm's gain, replicated over the slices that read it.

use crate::tensor::Chip;
use furiosa_opt_std::prelude::*;

axes![Replica = 512];
pub type Replicated<Head> = m![Replica, Head];
pub(crate) type Scale<Head> = DmTensor<bf16, Chip, m![Replica / 256], m![Replica % 256], m![Head]>;
