//! Packed multi-clip 4-PE batching (`4x32`, `2x32`, `2x64`) for [`Code2Wav::decode_batch`].

use super::base::{pack_offsets, upload_offsets};
use super::pe4::{PE4_SPANS, pre_conv_slice_pe4, run_span_slice_pe4};
use super::*;

#[derive(Clone, Copy)]
pub(super) struct PackedWindow {
    slot: usize,
    start_global: usize,
    from_offset: usize,
    live_frames: usize,
    win_len: usize,
}

pub(super) async fn decode_packed_windows_pe4(
    device: &mut Device,
    pe4: &WaveformPe4,
    latents_buf: &HbmBuffer,
    latents_frames: usize,
    windows: &[PackedWindow],
    n_slots: usize,
) -> io::Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); n_slots];
    let active: Vec<PackedWindow> = windows
        .iter()
        .copied()
        .filter(|w| w.live_frames > 0 && w.win_len > 0)
        .collect();
    if active.is_empty() {
        return Ok(out);
    }
    let fb = 4 * First::SIZE * size_of::<bf16>();
    let mut cursor = 0;
    while cursor < active.len() {
        let mut group_end = cursor;
        let mut total_w = 0;
        while group_end < active.len() {
            let next_w = active[group_end].win_len;
            if (group_end > cursor && total_w + next_w > SPAN96) || next_w > SPAN96 {
                break;
            }
            total_w += next_w;
            group_end += 1;
        }
        if group_end == cursor {
            let w = active[cursor];
            let from = w.start_global + w.from_offset;
            out[w.slot] = decode_latents_range_pe4(
                device,
                pe4,
                latents_buf,
                latents_frames,
                from,
                from + w.live_frames,
            )
            .await?;
            cursor += 1;
            continue;
        }
        let group = &active[cursor..group_end];
        if group.len() == 1 && total_w > SPAN64 && total_w <= SPAN64 + 4 && latents_frames >= SPAN64
        {
            let w = group[0];
            let from = w.start_global + w.from_offset;
            out[w.slot] = decode_latents_range_pe4(
                device,
                pe4,
                latents_buf,
                latents_frames,
                from,
                from + w.live_frames,
            )
            .await?;
            cursor = group_end;
            continue;
        }
        let span_frames = PE4_SPANS
            .iter()
            .copied()
            .find(|&s| total_w <= s)
            .unwrap_or(SPAN96);
        let (input_buf, zero_copy_base): (HbmBuffer, Option<usize>) = if group.len() == 1 {
            let w = group[0];
            if w.start_global + span_frames <= latents_frames {
                let buf = latents_buf
                    .alias(w.start_global * fb..(w.start_global + span_frames) * fb)
                    .map_err(io::Error::other)?;
                (buf, Some(w.start_global))
            } else if latents_frames >= span_frames && w.from_offset >= HALO {
                let base = latents_frames - span_frames;
                let buf = latents_buf
                    .alias(base * fb..latents_frames * fb)
                    .map_err(io::Error::other)?;
                (buf, Some(base))
            } else {
                let buf = HbmBuffer::alloc(device, span_frames * fb).map_err(io::Error::other)?;
                let src = latents_buf
                    .alias(w.start_global * fb..(w.start_global + w.win_len) * fb)
                    .map_err(io::Error::other)?;
                let mut dst = buf.alias(0..w.win_len * fb).map_err(io::Error::other)?;
                copy(device, [(&src, &mut dst)])?;
                (buf, None)
            }
        } else {
            let buf = HbmBuffer::alloc(device, span_frames * fb).map_err(io::Error::other)?;
            let mut off = 0;
            for w in group {
                let src = latents_buf
                    .alias(w.start_global * fb..(w.start_global + w.win_len) * fb)
                    .map_err(io::Error::other)?;
                let mut dst = buf
                    .alias(off * fb..(off + w.win_len) * fb)
                    .map_err(io::Error::other)?;
                copy(device, [(&src, &mut dst)])?;
                off += w.win_len;
            }
            (buf, None)
        };
        let wave = run_span_slice_pe4(device, pe4, &input_buf, 0, span_frames).await?;
        let mut off = 0;
        for w in group {
            let live_start = match zero_copy_base {
                Some(base) => w.start_global + w.from_offset - base,
                None => off + w.from_offset,
            };
            out[w.slot] = wave[live_start * SAMPLES..(live_start + w.live_frames) * SAMPLES]
                .iter()
                .map(|s| s.to_f32())
                .collect();
            off += w.win_len;
        }
        cursor = group_end;
    }
    Ok(out)
}

pub(super) fn build_packed_windows(
    slot_size: usize,
    items: &[Option<(&[[i32; GROUPS]], usize)>],
) -> Vec<PackedWindow> {
    items
        .iter()
        .enumerate()
        .filter_map(|(slot, item)| {
            let (frames, skip) = (*item)?;
            let from = skip.min(frames.len());
            let to = frames.len();
            let start_local = from.saturating_sub(HALO);
            Some(PackedWindow {
                slot,
                start_global: slot * slot_size + start_local,
                from_offset: from - start_local,
                live_frames: to - from,
                win_len: to.saturating_sub(start_local),
            })
        })
        .collect()
}

pub(super) fn run_packed_pre_conv_pe4<TotalF, SlotF, TotalTile, SlotTile>(
    device: &mut Device,
    framed: &HbmBuffer,
    pre_conv: &CausalConv<Quantized, Latent, Tap3>,
    slot_size: usize,
    slot_lens: &[usize],
) -> io::Result<Signal<TotalF, Latent>>
where
    TotalF: AxisName + Send + Sync,
    SlotF: AxisName + Send + Sync,
    TotalTile: AxisName + Send + Sync,
    SlotTile: AxisName + Send + Sync,
{
    let q_row = Quantized::SIZE * size_of::<bf16>();
    let zeros2 = framed.alias(0..2 * q_row).map_err(io::Error::other)?;
    let can_fuse = slot_lens[..slot_lens.len() - 1]
        .iter()
        .all(|&n| n + 2 <= slot_size);
    if can_fuse {
        for s in 0..slot_lens.len() - 1 {
            let boundary_row = LEAD + (s + 1) * slot_size - 2;
            let mut boundary = framed
                .alias(boundary_row * q_row..(boundary_row + 2) * q_row)
                .map_err(io::Error::other)?;
            copy(device, [(&zeros2, &mut boundary)])?;
        }
        let mut out = Signal::<TotalF, Latent>::alloc(device).map_err(io::Error::other)?;
        pre_conv_slice_pe4::<TotalF, TotalTile>(device, framed, pre_conv, LEAD, &mut out)?;
        Ok(out)
    } else {
        let l_row = Latent::SIZE * size_of::<bf16>();
        let buf = HbmBuffer::alloc(device, TotalF::SIZE * l_row).map_err(io::Error::other)?;
        for s in 0..slot_lens.len() {
            if s > 0 {
                let boundary_row = LEAD + s * slot_size - 2;
                let mut boundary = framed
                    .alias(boundary_row * q_row..(boundary_row + 2) * q_row)
                    .map_err(io::Error::other)?;
                copy(device, [(&zeros2, &mut boundary)])?;
            }
            let mut dst: Signal<SlotF, Latent> =
                alias(&buf, s * slot_size * l_row..(s + 1) * slot_size * l_row)?;
            pre_conv_slice_pe4::<SlotF, SlotTile>(
                device,
                framed,
                pre_conv,
                LEAD + s * slot_size,
                &mut dst,
            )?;
        }
        alias(&buf, ..)
    }
}

pub(super) async fn speak_packed_pe4<P, TotalF, SlotF, TotalTile, SlotTile, TMod>(
    device: &mut Device,
    codec: &Codec,
    f_pe4: &FrontPe4,
    w_pe4: &WaveformPe4,
    slot_size: usize,
    items: &[Option<(&[[i32; GROUPS]], usize)>],
    run_q: impl FnOnce(
        &mut Device,
        &HbmTensor<i32, Chip, m![P]>,
        &mut Signal<TotalF, Quantized>,
    ) -> io::Result<()>,
    pt_launch: TMod,
) -> io::Result<Vec<Vec<f32>>>
where
    P: AxisName,
    TotalF: AxisName + Send + Sync,
    SlotF: AxisName + Send + Sync,
    TotalTile: AxisName + Send + Sync,
    SlotTile: AxisName + Send + Sync,
    TMod: DeviceSend
        + Sync
        + for<'s, 'x> furiosa_opt_models::Module<
            &'x Signal<TotalF, Latent>,
            (),
            &'s mut (),
            Output = Signal<TotalF, Latent>,
        >,
{
    let slots_vec: Vec<(usize, &[[i32; GROUPS]])> = items
        .iter()
        .enumerate()
        .filter_map(|(s, it)| it.map(|(c, _)| (s * slot_size, c)))
        .collect();
    let offs = pack_offsets(TotalF::SIZE, &slots_vec)?;
    let offsets_t: HbmTensor<i32, Chip, m![P]> = upload_offsets(device, &offs).await?;
    let mut q_dst: Signal<TotalF, Quantized> = window(&codec.front.framed, LEAD)?;
    run_q(device, &offsets_t, &mut q_dst)?;
    let lens: Vec<usize> = items
        .iter()
        .map(|it| it.map_or(0, |(c, _)| c.len()))
        .collect();
    let latent = run_packed_pre_conv_pe4::<TotalF, SlotF, TotalTile, SlotTile>(
        device,
        &codec.front.framed,
        &f_pe4.pre_conv,
        slot_size,
        &lens,
    )?;
    let latent = Function::new(pt_launch, forward_pe4)
        .forward(device, (), &mut (), &latent)
        .await?;
    let lat_buf = if TotalF::SIZE == FRAMES64 {
        let x: Signal<Frames64, Latent> = alias(&latent.into_buffer(), ..)?;
        run_upsample_conv_pe4::<
            Frames64,
            Twice64,
            Latents64,
            Tile32,
            Tile32,
            Tile64,
            Tile64,
            Tile32,
            Tile128,
            32,
            64,
            64,
            128,
            32,
            64,
        >(device, &codec.waveform, w_pe4, &x)
        .await?
        .into_buffer()
    } else {
        let x: Signal<Frames, Latent> = alias(&latent.into_buffer(), ..)?;
        run_upsample_conv_pe4::<
            Frames,
            Twice,
            Latents,
            Tile64,
            Tile32,
            Tile128,
            Tile64,
            Tile32,
            Tile256,
            64,
            128,
            128,
            256,
            64,
            128,
        >(device, &codec.waveform, w_pe4, &x)
        .await?
        .into_buffer()
    };
    let wins = build_packed_windows(slot_size, items);
    decode_packed_windows_pe4(device, w_pe4, &lat_buf, TotalF::SIZE, &wins, items.len()).await
}
