//! Heads rotated where they lie in data memory.

use super::Rotary;
use crate::Module;
use crate::functional::rotary::{CoefficientRows, HeadSlice, Rotation, RowAxis, rotate};
use crate::tensor::prelude::*;

impl<'a, 'b, Head: AxisName, Chips: M, C: M, S: Cells, RowElem: RowAxis, Cap: AxisName>
    Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b Rotation<Head, Chips, Cap>,
        usize,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation, index): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b Rotation<Head, Chips, Cap>,
            usize,
        ),
    ) -> Self::Output {
        let tile = index % const { Cap::SIZE / RowElem::Tile::SIZE };
        rotate(device, (input, &rotation.low, &rotation.high, tile))
    }
}

impl<
    'a,
    'b,
    'c,
    Head: AxisName,
    Chips: M,
    C: M,
    CCoeff: M,
    S: Cells,
    SCoeff: Cells,
    RowElem: RowAxis,
>
    Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        &'c DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
            &'c DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        ),
    ) -> Self::Output {
        let (input, low, high) = args;
        rotate(device, (input, low, high))
    }
}

impl<'a, 'b, 'c, Head: AxisName, Chips: M, C: M, S: Cells, RowElem: RowAxis, Cap: AxisName>
    Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &'b CoefficientRows<Cap, Head, Chips>,
        &'c CoefficientRows<Cap, Head, Chips>,
        usize,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, low, high, index): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &'b CoefficientRows<Cap, Head, Chips>,
            &'c CoefficientRows<Cap, Head, Chips>,
            usize,
        ),
    ) -> Self::Output {
        let tile = index % const { Cap::SIZE / RowElem::Tile::SIZE };
        rotate(device, (input, low, high, tile))
    }
}

impl<
    'a,
    'b,
    Head: AxisName,
    Chips: M,
    C: M,
    S: HeadSlice<Head, Part>,
    RowTile: Cells,
    Part: Count + 'static,
    R: AxisName,
>
    Module<(
        &'a DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>,
        &'b Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation): (
            &'a DmTensor<bf16, Chips, C, S, m![{ RowTile }, Head % ({ Part })]>,
            &'b Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotate(device, (input, rotation))
    }
}
