//! Rows of heads in HBM, rotated tile by tile.

use super::Rotary;
use crate::Module;
use crate::functional::attention::full::heads::tiles;
use crate::functional::elementwise::cast::ConvertTo;
use crate::functional::rotary::{Rotation, rotate_heads, rotate_pair, rotate_rows};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

impl<'q, 'k, Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    Module<(
        (
            &'q HbmTensor<bf16, Chips, m![R, Width]>,
            &'k HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, Width]>,
        HbmTensor<bf16, Chips, m![R, Width]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                &'q HbmTensor<bf16, Chips, m![R, Width]>,
                &'k HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        (
            rotate_heads::<Width, R, Head, Chips, _, _>(device, query, rotation),
            rotate_heads::<Width, R, Head, Chips, _, _>(device, key, rotation),
        )
    }
}

impl<'q, 'k, Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    Module<(
        (
            &'q tiles::Major<R, Width, Head, Chips>,
            &'k tiles::Major<R, Width, Head, Chips>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        tiles::Major<R, Width, Head, Chips>,
        tiles::Major<R, Width, Head, Chips>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                &'q tiles::Major<R, Width, Head, Chips>,
                &'k tiles::Major<R, Width, Head, Chips>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        (
            rotate_heads::<Width, R, Head, Chips, _, _>(device, query, rotation),
            rotate_heads::<Width, R, Head, Chips, _, _>(device, key, rotation),
        )
    }
}

/// Rotate the HBM query/key tiles intersecting one shared live interval.
///
/// Partial edge tiles must also be initialized in both inputs. The row tile has
/// `2 * (256 / next_power_of_two((Width / Head) / kept)) * depth` rows, where
/// `kept = max(1, 256 / Head)` and `depth` is 8 for heads at most 64 wide, otherwise 4.
/// The returned interval remains exactly the input interval; aligned intervals touch no
/// surrounding rows. Empty work reads neither tensors nor coefficient tables.
impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    Module<(
        Live<
            (
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            R,
        >,
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = Live<
        (
            HbmTensor<bf16, Chips, m![R, Width]>,
            HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        R,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (input, rotation): (
            Live<
                (
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                    &HbmTensor<bf16, Chips, m![R, Width]>,
                ),
                R,
            >,
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        let (mut query, mut key) = (HbmTensor::new(), HbmTensor::new());
        self.write_live(device, (input, rotation), (&mut query, &mut key))
            .with((query, key))
    }
}

impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    Module<(
        &(
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, Width]>,
        HbmTensor<bf16, Chips, m![R, Width]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (rows, rotation): (
            &(
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotate_pair::<Width, R, Head, Chips, _, _>(device, *rows, rotation)
    }
}

impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>
    Module<(
        &(
            &tiles::Major<R, Width, Head, Chips>,
            &tiles::Major<R, Width, Head, Chips>,
        ),
        &Rotation<Head, Chips, R>,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = (
        tiles::Major<R, Width, Head, Chips>,
        tiles::Major<R, Width, Head, Chips>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (rows, rotation): (
            &(
                &tiles::Major<R, Width, Head, Chips>,
                &tiles::Major<R, Width, Head, Chips>,
            ),
            &Rotation<Head, Chips, R>,
        ),
    ) -> Self::Output {
        rotate_pair::<Width, R, Head, Chips, _, _>(device, *rows, rotation)
    }
}

impl<
    Head: AxisName,
    Rotated: AxisName,
    Q: M,
    K: M,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chip: M,
>
    Module<(
        (
            HbmTensor<bf16, Chip, m![{ Q }, Head]>,
            HbmTensor<bf16, Chip, m![{ K }, Head]>,
        ),
        &Rotation<Rotated, Chip>,
    )> for Rotary<Head, Rotated, D, Chip>
where
    bf16: ConvertTo<D>,
{
    type Output = (
        HbmTensor<bf16, Chip, m![{ Q }, Head]>,
        HbmTensor<D, Chip, m![{ K }, Head]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), rotation): (
            (
                HbmTensor<bf16, Chip, m![{ Q }, Head]>,
                HbmTensor<bf16, Chip, m![{ K }, Head]>,
            ),
            &Rotation<Rotated, Chip>,
        ),
    ) -> Self::Output {
        (
            rotate_rows::<_, _, _, Q, bf16>(device, query, rotation),
            rotate_rows::<_, _, _, K, D>(device, key, rotation),
        )
    }
}
