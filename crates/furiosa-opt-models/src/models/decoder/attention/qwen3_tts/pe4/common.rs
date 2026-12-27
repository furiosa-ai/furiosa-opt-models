//! Private 1-cluster (`m![1]`, 256-slice) aliases and vector/sub pipeline helpers
//! shared by the 4-PE Qwen3-TTS Mimi and Speaker Encoder kernels.

use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub(super) type Dm1<D, S, E> = DmTensor<D, Chip, m![1], S, E>;
pub(super) type Vrf1<D, S, E> = VrfTensor<D, Chip, m![1], S, E>;

macro_rules! sub_vrf {
    ($dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?) => {
        $dev.sub.begin($src).fetch::<$f0, $f1>().collect::<sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1)>().to_vrf()
    };
    (cast $dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?) => {
        $dev.sub.begin($src).fetch::<$f0, $f1>().fetch_cast::<f32>().collect::<sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1)>().to_vrf()
    };
    (@or $a:ty ; $b:ty) => { $a };
    (@or ; $b:ty) => { $b };
}

macro_rules! vec_main {
    (@go $b:expr, $c0:ty, $c1:ty, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        $b.collect::<$c0, $c1>().vector_init().vector_intra_slice_tag($tag)$(.$op $(::<$($t),+>)? ($($a),*))*.vector_final()
    };
    ($dev:expr, $src:expr, $f0:ty, $f1:ty, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        vec_main!(@go $dev.main.begin($src).fetch::<$f0, $f1>(), $f0, $f1, $tag $(, .$op $(::<$($t),+>)? ($($a),*))*)
    };
    (cast $dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        vec_main!(@go $dev.main.begin($src).fetch::<$f0, $f1>().fetch_cast::<f32>(), sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1), $tag $(, .$op $(::<$($t),+>)? ($($a),*))*)
    };
}
