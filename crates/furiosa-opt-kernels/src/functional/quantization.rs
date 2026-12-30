//! Rows as the codes a quantized weight reads.

pub(crate) mod nvfp4 {
    pub(crate) use crate::kernels::linear::nvfp4::quantize_half;
    pub(crate) use crate::kernels::linear::nvfp4::rows::quantize_rows;
}
