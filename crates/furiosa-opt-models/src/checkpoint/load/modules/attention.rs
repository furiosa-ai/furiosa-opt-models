//! [`Load`] implementations for attention and its projections.

use furiosa_opt_kernels::kernels::attention::full::Joint;
use furiosa_opt_kernels::modules::attention::{Attention, Full, NormalizedQkv, Projection};
use furiosa_opt_kernels::modules::linear::{Linear, joint};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;

use crate::Error;
use crate::checkpoint::load::{HostReader, Target};
use crate::checkpoint::{Load, Loader, Reader};
use crate::tensor::TensorView;

impl<Qkv: Load, Cache: Load, Attend: Load, Project: Load> Load
    for Attention<Qkv, Cache, Attend, Project>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("output", "o_proj")], Self::build)
    }
}

impl<Proj: Load, QueryNorm: Load, KeyNorm: Load> Load for NormalizedQkv<Proj, QueryNorm, KeyNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("query_norm", "q_norm"), ("key_norm", "k_norm")],
            Self::build,
        )
    }
}

impl<Query: Load, Key: Load, Value: Load> Load for Projection<Query, Key, Value> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")],
            Self::build,
        )
    }
}

impl<Qkv: Load, Attend: Load, Project: Load> Load for Full<Qkv, Attend, Project> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("qkv", ""), ("attend", ""), ("output", "out_proj")],
            Self::build,
        )
    }
}

fn joint_qkv<In: AxisName, W: AxisName, Chips: M, Head: AxisName, Rotated: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>, Error> {
    const { assert!(W::SIZE > 0 && In::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE)) };
    let rows = Joint::<W>::SIZE;
    let (name, dtype) = loader.expect_shape(&[rows, In::SIZE])?;
    TensorView::admit_bf16(dtype, &name)?;
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        let data = view.bf16(&name)?;
        let src: &[u8] = &data;
        let (count, row) = (W::SIZE / Head::SIZE, In::SIZE * size_of::<bf16>());
        let mut joint = vec![0_u8; rows * row];
        for head in 0..count {
            for part in 0..3 {
                for dim in 0..Head::SIZE {
                    let to = match part {
                        2 => dim,
                        _ => Rotary::<Head, Rotated>::paired(dim),
                    };
                    let from = ((head * 3 + part) * Head::SIZE + dim) * row;
                    let at = ((part * count + head) * Head::SIZE + to) * row;
                    joint[at..][..row].copy_from_slice(&src[from..][..row]);
                }
            }
        }
        let joint = joint.repeat(Chips::SIZE);
        TensorView::typed(HostBuffer::from_vec(joint), &name)
    }))
}

/// Projects every row on each chip, so each takes all heads.
impl<In: AxisName, W: AxisName, Chips: M + 'static, T, Head: AxisName, Rotated: AxisName> Load
    for joint::Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated>
where
    Linear<In, Joint<W>, Chips, T>:
        Target<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("0", "qkv_proj.weight", |l| {
                l.leaf(joint_qkv::<In, W, Chips, Head, Rotated>)
            })
            .map(Self::new)
        })
    }
}
