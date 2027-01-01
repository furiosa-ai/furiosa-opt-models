//! Images as rows of patches, and back.

use crate::Module;
use crate::functional::convolution::image::{Grid, Image};
use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, memory::Rows, prelude::*, view};
use std::marker::PhantomData;

/// Restore CHW images from row-major patches, each a `Payload` of its rows, columns and channels.
#[derive(DeviceSend)]
pub struct Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Payload>(
    pub PhantomData<(Channels, Height, Width, PatchHeight, PatchWidth, Payload)>,
);

impl<Channels, Height, Width, PatchHeight, PatchWidth, Payload> Clone
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Payload>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<Channels, Height, Width, PatchHeight, PatchWidth, Payload> Copy
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Payload>
{
}

impl<Channels, Height, Width, PatchHeight, PatchWidth, Payload> Default
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Payload>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// One permuting copy of the patches: the patch at `(h, w)` is row `h * (Width / PatchWidth) + w`.
impl<
    Channels: AxisName,
    Height: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
    Payload: Cells,
    Packed: AxisName,
> Module<&Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>>
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Payload>
{
    type Output = Image<Channels, Height, Width>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>,
    ) -> Self::Output {
        let mut image = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<
                    HbmTensorView<
                        _,
                        m![1],
                        m![Height / PatchHeight, Width / PatchWidth, { Payload }],
                    >,
                    _,
                >(rows.view()),
                image.view_mut(),
            ),
        );
        image
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::flux_transformer_2d_model::Pack;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![
        Channels = 24,
        Height = 8,
        Width = 12,
        Features = 96,
        Two = 2
    ];

    type Patches = Grid<Height, Width, Two, Two>;

    #[device(chip = 1)]
    fn packed(
        device: &mut Device,
        image: &Image<Channels, Height, Width>,
    ) -> Rows<f32, Patches, Features> {
        Pack::<Features, Two, Two>(PhantomData).forward(device, image)
    }

    /// Row `(h, w)` feature `(c, ph, pw)` of the packed patches is pixel `(c, 2h + ph, 2w + pw)`.
    #[tokio::test(flavor = "current_thread")]
    async fn packs_channel_first_patches() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let (c, h, w) = (Channels::SIZE, Height::SIZE, Width::SIZE);
        let pixels: Vec<f32> = (0..c * h * w).map(|index| index as f32).collect();
        let image = HostTensor::<f32, m![Channels, Height, Width]>::from_vec(pixels)
            .to_hbm::<m![1], m![Channels, Height, Width]>(&mut device.pdma)
            .await
            .unwrap();
        let rows = launch(packed, (&mut device, &image))
            .await
            .unwrap()
            .to_host::<m![Patches, Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, got) in rows.iter().enumerate() {
            let (patch, feature) = (index / Features::SIZE, index % Features::SIZE);
            let (row, column) = (patch / (w / 2), patch % (w / 2));
            let (channel, dy, dx) = (feature / 4, feature / 2 % 2, feature % 2);
            let pixel = (channel * h + 2 * row + dy) * w + 2 * column + dx;
            assert_eq!(*got, pixel as f32, "patch {patch} feature {feature}");
        }
    }

    #[device(chip = 1)]
    fn unpacked(
        device: &mut Device,
        rows: &Rows<f32, Patches, Features>,
    ) -> Image<Channels, Height, Width> {
        type Payload = m![Channels, Height % Two, Width % Two];
        Unpatch::<Channels, Height, Width, Two, Two, Payload>(PhantomData).forward(device, rows)
    }

    /// Unpatching channel-first patches restores the image they were packed from.
    #[tokio::test(flavor = "current_thread")]
    async fn unpacks_what_it_packs() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let count = Channels::SIZE * Height::SIZE * Width::SIZE;
        let pixels: Vec<f32> = (0..count)
            .map(|index| (index * 7 % 1009) as f32 - 3.5)
            .collect();
        let image = HostTensor::<f32, m![Channels, Height, Width]>::from_vec(pixels.clone())
            .to_hbm::<m![1], m![Channels, Height, Width]>(&mut device.pdma)
            .await
            .unwrap();
        let rows = launch(packed, (&mut device, &image)).await.unwrap();
        let restored = launch(unpacked, (&mut device, &rows))
            .await
            .unwrap()
            .to_host::<m![Channels, Height, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(restored, pixels);
    }
}
