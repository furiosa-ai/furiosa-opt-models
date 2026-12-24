//! Stream a contiguous quarter of the vocabulary per chip. Only maxima and global
//! reverse token ranks cross chip boundaries.
use super::{Chips, Hidden, Vocabulary};
use crate::Module;
use crate::ops::linear::stream::{self, ToDm};
use crate::ops::normalization::Spread;
use crate::ops::reduction::Argmax;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Part;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Local = Part<Vocabulary, 4>;
pub type Block = stream::Block<Hidden, Local>;
pub type Pass = stream::PassRows<Hidden, Local>;
pub type Chunk = stream::Chunk<Hidden>;
pub type Order = stream::Ordered<Hidden, Local>;

#[derive(DeviceSend)]
pub struct Packed<X: Memory = Hbm> {
    pub matrix: X::Tensor<bf16, Chips, Order>,
}

#[derive(DeviceSend)]
pub struct Head<X: Memory = Hbm> {
    pub weight: Packed<X>,
    pub bias: X::Tensor<f32, Chips, m![Local]>,
    pub indices: X::Tensor<i32, Chips, m![Local]>,
}

impl<R: AxisName> Module<&HbmTensor<bf16, Chips, m![R, Hidden]>> for Head {
    type Output = HbmTensor<i32, Chips, m![R]>;
    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, Hidden]>,
    ) -> Self::Output {
        let hidden: Spread<Hidden, R, Chips> = input.to_dm(&mut device.tdma);
        let columns = ToDm::<Hidden>(PhantomData);
        let bias = columns.forward(device, &self.bias);
        let ranks = columns.forward(device, &self.indices);
        let select = Argmax::<Local, Chips, _>::new(ranks);
        let mut candidates = select.candidates::<R>();
        stream::ordered::<Hidden, Local, R, Chips>(
            device,
            &self.weight.matrix,
            &hidden,
            &bias,
            &mut candidates,
        );
        candidates
            .sharded::<Vocabulary>(device)
            .to_hbm(&mut device.tdma)
    }
}
