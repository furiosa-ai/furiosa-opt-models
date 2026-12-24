//! Thin driver example referencing the 4-chip joint block choice-contract entrypoints.

use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{
    PLAN, h3_v2_capture, h3_v2_prod,
};

fn main() {
    let _ = (PLAN, h3_v2_capture.topology(), h3_v2_prod.topology());
}
