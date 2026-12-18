//! Device operands for Gemma 4 decoder calls.

use super::super::{Batch, GroupOperands, StagedGroup, Table};
use super::cache::{CallPlan, HostOperands};
use super::geometry::{
    CacheWindow, FullCoordinates, FullWindows, SlidingCoordinates, SlidingWindows, Tables,
};
use super::{BatchRows, Hidden, LayerCaches, model};
use furiosa_opt_models::modules::attention;
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::rotary;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;
use std::io::{self, ErrorKind};
use std::ops::Range;

type SlidingRotation = rotary::Rotation<model::sliding::Head, Chip>;
type FullRotation = rotary::Rotation<model::full::Rotated, Chip>;
type SlidingRead = furiosa_opt_models::ops::attention::gqa::Read<model::sliding::Windows>;
type FullRead = furiosa_opt_models::ops::attention::gqa::Read<model::full::Windows>;

/// Device-resident operands for one Gemma 4 call; each attention group owns its own page IDs.
pub(super) struct CallOperands {
    pub(super) rows: usize,
    groups: Vec<StagedGroup<BatchRows, Tables, Chip>>,
    sliding_bias: HbmBuffer,
    sliding_low: HbmBuffer,
    sliding_high: HbmBuffer,
    full_bias: HbmBuffer,
    full_low: HbmBuffer,
    full_high: HbmBuffer,
    media: Vec<(usize, usize, HbmBuffer)>,
}

impl CallOperands {
    pub(super) async fn stage(
        device: &mut Device,
        batch: &Batch<'_, Infallible>,
        mut plan: CallPlan,
    ) -> io::Result<(CallPlan, Self)> {
        let HostOperands {
            rows,
            sliding_reads,
            full_reads,
            sliding_bias: sliding_bias_values,
            sliding_low: sliding_low_values,
            sliding_high: sliding_high_values,
            full_bias: full_bias_values,
            full_low: full_low_values,
            full_high: full_high_values,
        } = plan.take_host_operands();
        let group_operands = [
            GroupOperands {
                group: 0,
                table: Table::Blocks,
                reads: &sliding_reads,
            },
            GroupOperands {
                group: 1,
                table: Table::Blocks,
                reads: &full_reads,
            },
        ];
        let groups = batch
            .stage_groups::<BatchRows, Tables, Chip>(device, &group_operands)
            .await?;
        if groups.len() != 2 {
            return Err(io::Error::other(
                "Gemma 4 staging returned an incomplete cache-group set",
            ));
        }

        let sliding_bias = HostTensor::<f32, m![BatchRows, SlidingWindows, CacheWindow]>::from_vec(
            sliding_bias_values,
        )
        .to_hbm::<Chip, m![BatchRows, SlidingWindows, CacheWindow]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_buffer();
        let sliding_low =
            HostTensor::<bf16, m![BatchRows, SlidingCoordinates]>::from_vec(sliding_low_values)
                .to_hbm::<Chip, m![BatchRows, SlidingCoordinates]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_buffer();
        let sliding_high =
            HostTensor::<bf16, m![BatchRows, SlidingCoordinates]>::from_vec(sliding_high_values)
                .to_hbm::<Chip, m![BatchRows, SlidingCoordinates]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_buffer();
        let full_bias =
            HostTensor::<f32, m![BatchRows, FullWindows, CacheWindow]>::from_vec(full_bias_values)
                .to_hbm::<Chip, m![BatchRows, FullWindows, CacheWindow]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_buffer();
        let full_low =
            HostTensor::<bf16, m![BatchRows, FullCoordinates]>::from_vec(full_low_values)
                .to_hbm::<Chip, m![BatchRows, FullCoordinates]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_buffer();
        let full_high =
            HostTensor::<bf16, m![BatchRows, FullCoordinates]>::from_vec(full_high_values)
                .to_hbm::<Chip, m![BatchRows, FullCoordinates]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_buffer();

        let media = batch
            .input_overrides()
            .iter()
            .map(|(start, rows)| {
                let [count, width] = rows.shape.as_slice() else {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "Gemma 4 media features must have rank two",
                    ));
                };
                if *width != Hidden::SIZE {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "Gemma 4 media feature width differs from hidden size",
                    ));
                }
                Ok((
                    *start,
                    *count,
                    rows.buffer.alias(..).map_err(io::Error::other)?,
                ))
            })
            .collect::<io::Result<Vec<_>>>()?;

        let operands = Self {
            rows,
            groups,
            sliding_bias,
            sliding_low,
            sliding_high,
            full_bias,
            full_low,
            full_high,
            media,
        };
        Ok((plan, operands))
    }

    pub(super) fn context<'a>(
        &self,
        row: usize,
        layers: &'a mut LayerCaches,
    ) -> io::Result<model::Context<'a>> {
        let sliding = self.group(0)?;
        let full = self.group(1)?;
        let token = alias::<i32, Chip, m![1]>(
            &sliding.staged.tokens,
            Self::range(row, size_of::<i32>(), self.rows)?,
        )?;
        let sliding_context = attention::Context {
            positions: SlidingRotation {
                low: alias(
                    &self.sliding_low,
                    Self::range(
                        row,
                        model::sliding::Head::SIZE * size_of::<bf16>(),
                        self.rows,
                    )?,
                )?,
                high: alias(
                    &self.sliding_high,
                    Self::range(
                        row,
                        model::sliding::Head::SIZE * size_of::<bf16>(),
                        self.rows,
                    )?,
                )?,
            },
            write: alias(
                &sliding.reads[0],
                Self::range(row, size_of::<i32>(), self.rows)?,
            )?,
            read: SlidingRead {
                blocks: alias(
                    &sliding.reads[1],
                    Self::range(
                        row,
                        model::sliding::Windows::SIZE * BlockIndex::SIZE * size_of::<i32>(),
                        self.rows,
                    )?,
                )?,
                lengths: alias(
                    &sliding.reads[2],
                    Self::range(
                        row,
                        model::sliding::Windows::SIZE * size_of::<i32>(),
                        self.rows,
                    )?,
                )?,
                bias: alias(
                    &self.sliding_bias,
                    Self::range(
                        row,
                        model::sliding::Windows::SIZE * CacheWindow::SIZE * size_of::<f32>(),
                        self.rows,
                    )?,
                )?,
                rest: alias(
                    &sliding.reads[3],
                    Self::range(row, size_of::<i32>(), self.rows)?,
                )?,
            },
        };
        let full_context = attention::Context {
            positions: FullRotation {
                low: alias(
                    &self.full_low,
                    Self::range(
                        row,
                        model::full::Rotated::SIZE * size_of::<bf16>(),
                        self.rows,
                    )?,
                )?,
                high: alias(
                    &self.full_high,
                    Self::range(
                        row,
                        model::full::Rotated::SIZE * size_of::<bf16>(),
                        self.rows,
                    )?,
                )?,
            },
            write: alias(
                &full.reads[0],
                Self::range(row, size_of::<i32>(), self.rows)?,
            )?,
            read: FullRead {
                blocks: alias(
                    &full.reads[1],
                    Self::range(
                        row,
                        model::full::Windows::SIZE * BlockIndex::SIZE * size_of::<i32>(),
                        self.rows,
                    )?,
                )?,
                lengths: alias(
                    &full.reads[2],
                    Self::range(
                        row,
                        model::full::Windows::SIZE * size_of::<i32>(),
                        self.rows,
                    )?,
                )?,
                bias: alias(
                    &self.full_bias,
                    Self::range(
                        row,
                        model::full::Windows::SIZE * CacheWindow::SIZE * size_of::<f32>(),
                        self.rows,
                    )?,
                )?,
                rest: alias(
                    &full.reads[3],
                    Self::range(row, size_of::<i32>(), self.rows)?,
                )?,
            },
        };
        Ok(model::Context {
            token: Value::from(token),
            features: (),
            sliding: sliding_context,
            full: full_context,
            caches: (&mut layers.0, &mut layers.1),
        })
    }

    fn group(&self, group: usize) -> io::Result<&StagedGroup<BatchRows, Tables, Chip>> {
        self.groups
            .iter()
            .find(|staged| staged.group == group)
            .ok_or_else(|| io::Error::other("Gemma 4 staged cache group is missing"))
    }

    pub(super) fn feature(
        &self,
        row: usize,
    ) -> io::Result<Option<HbmTensor<bf16, Chip, m![Hidden]>>> {
        let mut feature = None;
        let row_bytes = Hidden::SIZE
            .checked_mul(size_of::<bf16>())
            .ok_or_else(|| io::Error::other("Gemma 4 media row size overflows"))?;
        for (start, count, buffer) in &self.media {
            let end = start
                .checked_add(*count)
                .ok_or_else(|| io::Error::other("Gemma 4 media span overflows"))?;
            if *start <= row && row < end {
                if feature.is_some() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "Gemma 4 media spans overlap",
                    ));
                }
                let offset = (row - start)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| io::Error::other("Gemma 4 media row offset overflows"))?;
                feature = Some(alias::<bf16, Chip, m![Hidden]>(
                    buffer,
                    offset..offset + row_bytes,
                )?);
            }
        }
        Ok(feature)
    }

    fn range(row: usize, bytes_per_row: usize, rows: usize) -> io::Result<Range<usize>> {
        let start = row
            .checked_mul(bytes_per_row)
            .filter(|_| row < rows)
            .ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidInput, "Gemma 4 row is out of range")
            })?;
        let end = start
            .checked_add(bytes_per_row)
            .ok_or_else(|| io::Error::other("Gemma 4 operand range overflows"))?;
        Ok(start..end)
    }
}
