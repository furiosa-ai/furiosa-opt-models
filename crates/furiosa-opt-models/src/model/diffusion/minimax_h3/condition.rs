//! Request-level conditioning with separate projection, refiner-layer and final-norm launches.
//! Runtime prompt padding and distribution supply chip-local text rows for denoising.

use super::flight::{self, Flight};
use crate::Error;
use crate::checkpoint::borrow;
use crate::model::forward;
use crate::tensor::alias;
use crate::work::block_on;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::{Denoiser, launch as kernel},
    embeddings::{self, Chips, Condition as Encoded, Width},
    packing::{Capacity, DEFAULT_MAX_TEXT, Modality, PARTS, Packing},
    transformer,
};
use furiosa_opt_kernels::ops::functional::attention::flash;
use furiosa_opt_kernels::ops::functional::attention::packed::Span;
use furiosa_opt_kernels::ops::functional::embedding::gather::RowStorage;
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

type Projection = embeddings::Text<Encoded, Width, Chips>;
type Layer = transformer::RefinerLayer;
type Norm = transformer::Norm;
type RefinerKeys = Rows<3>;
type Hidden<const N: usize> = HbmTensor<bf16, Chips, m![{ Symbol<Span<N, N>> }, Width]>;

/// Completed chip-local text remains bound to the geometry that selected its rows.
pub(super) struct Text<T: AxisName> {
    pub(super) packing: Packing,
    pub(super) rows: HbmTensor<bf16, Chips, m![T, Width]>,
}

/// Stateless conditioning launcher; weights are borrowed from the pipeline owner on each call.
pub(super) struct Conditioner<const N: usize, T: AxisName> {
    shape: std::marker::PhantomData<T>,
}

impl<const N: usize, T: AxisName> Copy for Conditioner<N, T> {}

impl<const N: usize, T: AxisName> Clone for Conditioner<N, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const N: usize, T: AxisName + Send + Sync> Conditioner<N, T> {
    /// Validates text capacity and primes conditioning entries on `device`.
    pub(super) fn new(device: &mut Device) -> Result<Self, Error> {
        let capacity = Capacity::new(N)?;
        if N > DEFAULT_MAX_TEXT || !N.is_multiple_of(64) || T::SIZE < capacity.pack(N)?.text_rows()
        {
            return Err(invalid(
                "compiled text conditioning shapes do not hold the configured capacity",
            ));
        }
        Loadable::<(
            &mut Device,
            &kernel::Condition<'_, '_>,
            (
                &RowStorage<Encoded, bf16, Chips>,
                &HbmTensor<i32, Chips, m![{ Symbol<Span<N, N>> }]>,
            ),
        )>::load(forward, device)
        .map_err(Error::device("text conditioner"))?;
        Loadable::<(
            &mut Device,
            &kernel::RefinerLayer<'_, '_>,
            (
                Hidden<N>,
                (
                    &flash::Visible<RefinerKeys, Chips>,
                    &flash::KeyCount<RefinerKeys, Chips>,
                ),
            ),
        )>::load(forward, device)
        .map_err(Error::device("text conditioner"))?;
        Loadable::<(&mut Device, &kernel::RefinerNorm<'_, '_>, &Hidden<N>)>::load(forward, device)
            .map_err(Error::device("text conditioner"))?;
        Ok(Self {
            shape: std::marker::PhantomData,
        })
    }

    /// Launch projection, refiner layer 0, refiner layer 1 and final normalization in order.
    /// Read the first of four output replicas, zero non-token rows and distribute text to the
    /// four parts once per request. The checked packing determines each part's valid text rows.
    pub(super) async fn prepare(
        &self,
        weights: &Denoiser<Hbm>,
        device: &mut Device,
        packing: Packing,
        rows: Vec<HbmBuffer>,
    ) -> Result<Text<T>, Error> {
        let metadata = Arc::new(block_on(Prepared::<N>::new(packing, rows)?.upload(device))?);
        for row in metadata.rows.iter() {
            row.ready()
                .await
                .map_err(Error::device("text conditioner"))?;
        }
        let workspace = Workspace::allocate(device, metadata)?;
        let layers = weights.refiner.0.len();
        let mut flight = Flight::new(workspace, layers + 2);
        let accepted = {
            let model = borrow::<Projection>(&weights.embeddings.text);
            let work = flight.held_mut();
            let mut output: Hidden<N> = alias(&work.hidden[0], ..)?;
            flight::submit_into(
                device,
                kernel::Condition { model: &model },
                forward,
                (&work.metadata.rows, &work.metadata.offsets),
                &mut output,
            )?
        };
        flight.submitted(accepted);
        for at in 0..layers {
            let accepted = {
                let model = borrow::<Layer>(&weights.refiner.0[at]);
                let work = flight.held_mut();
                let input: Hidden<N> = alias(&work.hidden[at % 2], ..)?;
                let mut output: Hidden<N> = alias(&work.hidden[(at + 1) % 2], ..)?;
                flight::submit_into(
                    device,
                    kernel::RefinerLayer { model: &model },
                    forward,
                    (input, (&work.metadata.visible, &work.metadata.bound)),
                    &mut output,
                )?
            };
            flight.submitted(accepted);
        }
        let (output, accepted) = {
            let model = borrow::<Norm>(&weights.refiner.1);
            let work = flight.held_mut();
            let input: Hidden<N> = alias(&work.hidden[layers % 2], ..)?;
            let mut output: Hidden<N> = alias(&work.refined, ..)?;
            let accepted = flight::submit_into(
                device,
                kernel::RefinerNorm { model: &model },
                forward,
                &input,
                &mut output,
            )?;
            (output.into_buffer(), accepted)
        };
        flight.accepted(output, accepted);
        let hidden = completed(flight).await?;
        let refined: Hidden<N> = alias(&hidden, ..)?;
        refined
            .ready()
            .await
            .map_err(Error::device("text conditioner"))?;
        let refined = block_on(
            refined
                .to_host::<m![{Chips},{Symbol<Span<N,N>>},Width]>(&mut device.pdma)
                .into_future(),
        )
        .map(HostTensor::into_vec)
        .map_err(Error::device("text conditioner"))?;
        // Every chip refines the same prompt. Copy valid tokens from the first replica into
        // chip-local text parts, leaving every non-token row zero.
        let mut parts = vec![bf16::from_bits(0); PARTS * T::SIZE * Width::SIZE];
        for chip in 0..PARTS {
            let span = packing
                .part(chip)
                .expect("checked four-part packing")
                .span(Modality::Text);
            for row in span.valid_rows() {
                let token = packing
                    .token(chip, row)
                    .expect("valid text rows have semantic tokens");
                let source = token.modality_row() * Width::SIZE;
                let destination = (chip * T::SIZE + row - span.rows().start) * Width::SIZE;
                parts[destination..destination + Width::SIZE]
                    .copy_from_slice(&refined[source..source + Width::SIZE]);
            }
        }
        let rows = block_on(
            HostTensor::<bf16, m![{ Chips }, T, Width]>::from_vec(parts)
                .to_hbm(&mut device.pdma)
                .into_future(),
        )
        .map_err(Error::device("text conditioner"))?;
        Ok(Text { packing, rows })
    }

    /// Maximum conditioning storage, including independently allocated encoder rows. That
    /// source form also covers the framework's smaller single-upload row-view representation.
    /// Metadata copies initialize their own constants; no kernel reads the sizing rows.
    pub(super) fn workspace_bytes(&self, device: &mut Device) -> Result<usize, Error> {
        let packing = Capacity::new(N)?.pack(N)?;
        super::memory::measure(device, |device| {
            let rows = (0..N)
                .map(|_| {
                    <HbmTensor<bf16, Chips, m![Encoded]> as DeviceOutput>::alloc(device)
                        .map(HbmTensor::into_buffer)
                        .map_err(Error::device("text conditioner"))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let metadata = block_on(Prepared::<N>::new(packing, rows)?.upload(device))?;
            Workspace::allocate(device, Arc::new(metadata))
        })
    }
}

async fn completed<T>(flight: Flight<T>) -> Result<HbmBuffer, Error> {
    let [output]: [HbmBuffer; 1] = flight.finish().await?.try_into().map_err(|_| {
        Error::Internal("H3 conditioning stage returned an invalid output count".into())
    })?;
    Ok(output)
}

/// Two alternating refinement slots and a separate final output remain owned through all
/// accepted launches, together with their input rows and metadata.
struct Workspace<const N: usize> {
    metadata: Arc<Metadata<N>>,
    hidden: [HbmBuffer; 2],
    refined: HbmBuffer,
}

impl<const N: usize> Workspace<N> {
    fn allocate(device: &mut Device, metadata: Arc<Metadata<N>>) -> Result<Self, Error> {
        let row = || {
            Hidden::<N>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(Error::device("text conditioner"))
        };
        Ok(Self {
            metadata,
            hidden: [row()?, row()?],
            refined: row()?,
        })
    }
}

struct Prepared<const N: usize> {
    rows: RowStorage<Encoded, bf16, Chips>,
    offsets: Vec<i32>,
    tokens: usize,
}

impl<const N: usize> Prepared<N> {
    fn new(packing: Packing, rows: Vec<HbmBuffer>) -> Result<Self, Error> {
        if packing.capacity().max_text() != N || rows.len() != packing.text_tokens() {
            return Err(invalid(
                "encoder rows or capacity differ from the conditioning request",
            ));
        }
        let rows = rows
            .into_iter()
            .map(HbmTensor::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Error::device("text conditioner"))?
            .into();
        let offsets = (0..N)
            .map(|row| {
                row.min(packing.text_tokens())
                    .checked_mul(Encoded::SIZE)
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| invalid("H3 text row byte offset exceeds I32"))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            rows,
            offsets,
            tokens: packing.text_tokens(),
        })
    }

    async fn upload(mut self, device: &mut Device) -> Result<Metadata<N>, Error> {
        let zero: HbmTensor<bf16, Chips, m![Encoded]> = HostTensor::<bf16, m![Encoded]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("text conditioner"))?;
        self.rows.extend([zero]);
        let offsets = HostTensor::<i32, m![{Symbol<Span<N,N>>}]>::from_vec(self.offsets)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("text conditioner"))?;
        let keys = RefinerKeys::SIZE * flash::Span::SIZE;
        let visible =
            HostTensor::<bf16, m![{Symbol<RefinerKeys>},{Symbol<flash::Span>}]>::from_vec(
                (0..keys).map(|row| bf16::from_f32(if row < self.tokens { 1. } else { 0. })),
            )
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("text conditioner"))?;
        // The refiner repeats its initialized text envelope across three spans. A short prompt
        // changes visibility inside that envelope while the key work extent stays full.
        let bound = flash::KeyCount::upload(device, keys).await?;
        Ok(Metadata {
            rows: self.rows,
            offsets,
            visible,
            bound,
        })
    }
}

struct Metadata<const N: usize> {
    rows: RowStorage<Encoded, bf16, Chips>,
    offsets: HbmTensor<i32, Chips, m![{Symbol<Span<N,N>>}]>,
    visible: flash::Visible<RefinerKeys, Chips>,
    bound: flash::KeyCount<RefinerKeys, Chips>,
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}
