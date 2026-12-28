//! Shared tensor helpers (used by `speech/encoder.rs`, `speech/speaker.rs`, and the
//! 8-PE baseline path) plus PR #99's 8-PE baseline speech decoder implementation.

use super::*;

// ---------------------------------------------------------------------------
// Shared helpers (used by speech/encoder.rs, speech/speaker.rs, and PR #99 base)
// ---------------------------------------------------------------------------

pub(in crate::speech) async fn project<R, In, Out>(
    device: &mut Device,
    projection: &Biased<In, Out>,
    rows: &Signal<R, In>,
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    Function::new(projection, forward)
        .forward(device, (), &mut (), rows)
        .await
}

pub(in crate::speech) async fn add<R, W>(
    device: &mut Device,
    a: &Signal<R, W>,
    b: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    Function::new(&Add, forward)
        .forward(device, (), &mut (), (a, b))
        .await
}

pub(in crate::speech) async fn linear<R, In, Out, T>(
    device: &mut Device,
    linear: &Linear<In, Out, Chip, T>,
    rows: &Signal<R, In>,
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    T: DeviceSend + Sync,
    Linear<In, Out, Chip, T>:
        for<'x> furiosa_opt_models::Op<&'x Signal<R, In>, Output = Signal<R, Out>>,
{
    Function::new(linear, forward)
        .forward(device, (), &mut (), rows)
        .await
}

pub(in crate::speech) async fn combine<R, W, Op>(
    device: &mut Device,
    op: &Op,
    a: &Signal<R, W>,
    b: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Op: DeviceSend + Sync,
    Op: for<'x> furiosa_opt_models::Op<(&'x Signal<R, W>, &'x Signal<R, W>), Output = Signal<R, W>>,
{
    Function::new(op, forward)
        .forward(device, (), &mut (), (a, b))
        .await
}

pub fn recast<A: M, B: M>(
    tensor: HbmTensor<bf16, Chip, A>,
) -> io::Result<HbmTensor<bf16, Chip, B>> {
    alias(&tensor.into_buffer(), ..)
}

pub(in crate::speech) fn window<R: AxisName, W: AxisName>(
    framed: &HbmBuffer,
    start: usize,
) -> io::Result<Signal<R, W>> {
    let row = W::SIZE * size_of::<bf16>();
    alias(framed, start * row..(start + R::SIZE) * row)
}

pub(in crate::speech) fn frame<R: AxisName, W: AxisName>(
    device: &mut Device,
    framed: &HbmBuffer,
    start: usize,
    signal: Signal<R, W>,
) -> io::Result<Signal<R, W>> {
    let row = W::SIZE * size_of::<bf16>();
    let source = signal.into_buffer();
    let mut target = framed
        .alias(start * row..(start + R::SIZE) * row)
        .map_err(io::Error::other)?;
    copy(device, [(&source, &mut target)])?;
    window(framed, start)
}

pub(in crate::speech) async fn convolve_windows<R, In, Out, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    starts: [usize; N],
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let windows: [Signal<R, In>; N] = starts
        .iter()
        .map(|&s| window::<R, In>(framed, s))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    Function::new(Convolution(taps), forward)
        .forward(device, (), &mut (), &windows)
        .await
}

pub(in crate::speech) fn masked<R, W, Stacked, const HEADS: usize>(
    device: &mut Device,
    masks: &[Signal<R, W>; HEADS],
    keys: &HbmBuffer,
    buffer: &HbmBuffer,
) -> io::Result<Signal<Stacked, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Stacked: AxisName,
{
    const { assert!(Stacked::SIZE == HEADS * R::SIZE) };
    let bytes = R::SIZE * W::SIZE * size_of::<bf16>();
    let keys: Signal<R, W> = alias(keys, ..)?;
    let function = Function::new(&Multiply, forward);
    for (head, mask) in masks.iter().enumerate() {
        let mut block: Signal<R, W> = alias(buffer, head * bytes..(head + 1) * bytes)?;
        function.forward_into(device, (), &mut (), (&keys, mask), &mut block)?;
    }
    alias(buffer, ..)
}

pub(in crate::speech) fn norm_blocks<N, F, R, W, Stacked>(
    norm: &Function<N, F>,
    device: &mut Device,
    x: &Signal<R, W>,
    buffer: &HbmBuffer,
) -> io::Result<Signal<Stacked, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Stacked: AxisName,
    N: DeviceSend
        + for<'x> furiosa_opt_models::Module<&'x Signal<R, W>, (), &'x mut (), Output = Signal<R, W>>
        + Sync,
    F: Copy
        + Sync
        + for<'d, 'm, 'x, 's> DeviceFn<
            (&'d mut Device, &'m N, (), &'s mut (), &'x Signal<R, W>),
            Output = Signal<R, W>,
        >,
{
    const { assert!(Stacked::SIZE.is_multiple_of(R::SIZE)) };
    let bytes = R::SIZE * W::SIZE * size_of::<bf16>();
    for at in 0..Stacked::SIZE / R::SIZE {
        let mut block: Signal<R, W> = alias(buffer, at * bytes..(at + 1) * bytes)?;
        norm.forward_into(device, (), &mut (), x, &mut block)?;
    }
    alias(buffer, ..)
}

pub(super) fn pack_offsets(
    total_frames: usize,
    slots: &[(usize, &[[i32; GROUPS]])],
) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    let row = Code::SIZE * size_of::<bf16>();
    let mut offsets: Vec<i32> = (0..total_frames * GROUPS)
        .map(|at| ((at % GROUPS) * ENTRIES * row) as i32)
        .collect();
    for &(base_frame, codes) in slots {
        if base_frame + codes.len() > total_frames {
            return Err(invalid("codes exceed launch frame capacity"));
        }
        for (frame, entries) in codes.iter().enumerate() {
            for (group, &code) in entries.iter().enumerate() {
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&c| c < ENTRIES)
                    .ok_or_else(|| invalid("a code lies outside its codebook"))?;
                let at = (group * ENTRIES + code) * row;
                offsets[(base_frame + frame) * GROUPS + group] =
                    i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
            }
        }
    }
    Ok(offsets)
}

/// Plans byte offsets into `codebooks` for up to [`FRAMES`] frames.
pub fn offsets(codes: &[[i32; GROUPS]]) -> io::Result<Vec<i32>> {
    pack_offsets(FRAMES, &[(0, codes)])
}

pub(super) async fn upload_offsets<P: AxisName>(
    device: &mut Device,
    offs: &[i32],
) -> io::Result<HbmTensor<i32, Chip, m![P]>> {
    let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
    HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .try_into()
        .map_err(io::Error::other)
}

// ---------------------------------------------------------------------------
// PR #99 8-PE baseline path
// ---------------------------------------------------------------------------

pub(super) async fn snake_base<R, W>(
    device: &mut Device,
    snake: &Snake<W>,
    x: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    Function::new(SnakeBeta(snake), forward)
        .forward(device, (), &mut (), x)
        .await
}

pub(super) fn snake_framed_base<R, W>(
    device: &mut Device,
    snake: &Snake<W>,
    x: &Signal<R, W>,
    (framed, start): (&HbmBuffer, usize),
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    let mut activated = window(framed, start)?;
    Function::new(SnakeBeta(snake), forward).forward_into(
        device,
        (),
        &mut (),
        x,
        &mut activated,
    )?;
    Ok(activated)
}

pub(super) async fn causal_base<R, In, Out, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    (lead, apart): (usize, usize),
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let starts = core::array::from_fn(|tap| lead - (N - 1 - tap) * apart);
    convolve_windows::<R, In, Out, N>(device, framed, taps, starts).await
}

pub(super) async fn convnext_base<R>(
    device: &mut Device,
    block: &ConvNeXtBase,
    framed: &HbmBuffer,
    x: Signal<R, Latent>,
) -> io::Result<Signal<R, Latent>>
where
    R: AxisName + Send + Sync,
{
    let x = frame(device, framed, BASE_LEAD, x)?;
    let filtered: Signal<R, Latent> =
        recast(causal_base::<R, _, _, TAPS>(device, framed, &block.dwconv, (BASE_LEAD, 1)).await?)?;
    let normed: Signal<R, Latent> = Function::new(&block.norm, forward)
        .forward(device, (), &mut (), &filtered)
        .await?;
    let wide = project(device, &block.pwconv1, &normed).await?;
    let wide = Function::new(&Gelu, forward)
        .forward(device, (), &mut (), &wide)
        .await?;
    let narrow = project(device, &block.pwconv2, &wide).await?;
    add(device, &x, &narrow).await
}

pub(super) async fn unit_base<C, const N: usize>(
    device: &mut Device,
    unit: &UnitBase<C, N>,
    (framed, lead): (&HbmBuffer, usize),
    dilation: usize,
    x: &Signal<C::Rows, C>,
) -> io::Result<Signal<C::Rows, C>>
where
    C: Phased + Send + Sync,
    C::Out: Send + Sync,
    C::Rows: Send + Sync,
{
    let rows = lead / C::PHASES;
    snake_framed_base(device, &unit.act1, x, (framed, rows))?;
    let apart = row_dilation(C::PHASES, dilation);
    let filtered: Signal<C::Rows, C> =
        recast(causal_base::<C::Rows, _, _, N>(device, framed, &unit.conv1, (rows, apart)).await?)?;
    let activated = snake_base(device, &unit.act2, &filtered).await?;
    let projected: Signal<C::Rows, C> =
        recast(project::<C::Rows, _, _>(device, &unit.conv2, &activated).await?)?;
    add(device, x, &projected).await
}

pub(super) async fn block_base<
    RIn,
    ROut,
    In,
    Out,
    P,
    W,
    const A: usize,
    const B: usize,
    const C: usize,
>(
    device: &mut Device,
    block: &BlockBase<In, Out, P, W, A, B, C>,
    ((input, lead), output): ((&HbmBuffer, usize), (&HbmBuffer, usize)),
    x: &Signal<RIn, In>,
) -> io::Result<Signal<ROut, Out>>
where
    RIn: AxisName + Send + Sync,
    ROut: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    P: AxisName + Send + Sync,
    W: Phased + Send + Sync,
    W::Out: Send + Sync,
    W::Rows: Send + Sync,
{
    const {
        assert!(
            RIn::SIZE * P::SIZE == ROut::SIZE * Out::SIZE
                && ROut::SIZE * Out::SIZE == W::Rows::SIZE * W::SIZE
        )
    };
    snake_framed_base(device, &block.snake, x, (input, lead))?;
    let phased: Signal<RIn, P> =
        convolve_windows::<RIn, In, P, 2>(device, input, &block.transpose, [lead, lead - 1])
            .await?;
    let (u0, u1, u2) = &block.units;
    let x: Signal<W::Rows, W> = recast(phased)?;
    let x = unit_base(device, u0, output, DILATIONS[0], &x).await?;
    let x = unit_base(device, u1, output, DILATIONS[1], &x).await?;
    let x = unit_base(device, u2, output, DILATIONS[2], &x).await?;
    recast(x)
}

pub(super) async fn decode_base(
    device: &mut Device,
    waveform: &Waveform,
    base: &WaveformBase,
    x: &Signal<Frames, Latent>,
) -> io::Result<BaseWave> {
    let [first, second] = &waveform.upsample;
    let x: Signal<Twice, Latent> = upsample(device, first, &waveform.framed.twice, x).await?;
    let x: Signal<Latents, Latent> = upsample(device, second, &waveform.framed.latents, &x).await?;
    let x = convolve(device, waveform, x).await?;
    let x: Signal<BaseRows1, Second> = block_base(
        device,
        &base.block1,
        ((&base.first, BASE_LEAD), (&base.second, BASE_LEADS[0])),
        &x,
    )
    .await?;
    let x: Signal<BaseRows2, Third> = block_base(
        device,
        &base.block2,
        ((&base.second, BASE_LEADS[0]), (&base.third, BASE_LEADS[1])),
        &x,
    )
    .await?;
    let x: Signal<Pairs, Third2> = recast(x)?;
    let x: Signal<BaseRows3, FourthBase> = block_base(
        device,
        &base.block3,
        (
            (&base.third, BASE_LEADS[1] / 2),
            (&base.fourth, BASE_LEADS[2]),
        ),
        &x,
    )
    .await?;
    let x: Signal<Quads, Fourth4> = recast(x)?;
    let x: Signal<BaseRows4, FifthBase> = block_base(
        device,
        &base.block4,
        (
            (&base.fourth, BASE_LEADS[2] / 4),
            (&base.fifth, BASE_LEADS[3]),
        ),
        &x,
    )
    .await?;
    let x: Signal<Sixteens, Fifth16> = recast(x)?;
    snake_framed_base(device, &base.snake, &x, (&base.output_buf, BLOCK / 16))?;
    let windows: [Signal<BaseBlocks, WindowBase>; 2] = [
        window::<BaseBlocks, WindowBase>(&base.output_buf, 1)?,
        window::<BaseBlocks, WindowBase>(&base.output_buf, 0)?,
    ];
    Function::new(OutputHead(&base.output), forward)
        .forward(device, (), &mut (), &windows)
        .await
}

pub(super) async fn rotate_base(
    device: &mut Device,
    [cos, sin]: &[Signal<Frames, Attention>; 2],
    [own, turned]: &[Linear<Narrow, Attention, Chip>; 2],
    x: &Signal<Frames, Narrow>,
) -> io::Result<Signal<Frames, Attention>> {
    let p_own = linear(device, own, x).await?;
    let a = combine(device, &Multiply, &p_own, cos).await?;
    let p_turned = linear(device, turned, x).await?;
    let b = combine(device, &Multiply, &p_turned, sin).await?;
    add(device, &a, &b).await
}

pub(super) async fn layer_base(
    device: &mut Device,
    front: &FrontBase,
    layer: &LayerBase,
    x: Signal<Frames, Narrow>,
) -> io::Result<Signal<Frames, Narrow>> {
    let norm_in = Function::new(&layer.input_layernorm, forward);
    let normed = norm_in.forward(device, (), &mut (), &x).await?;
    let q = rotate_base(device, &front.rotation, &layer.q, &normed).await?;
    let k = rotate_base(device, &front.rotation, &layer.k, &normed).await?;
    let [keys_buf, normed_buf] = &front.repeated;
    let keys = masked::<Frames, Attention, Keyed, { GROUPS }>(
        device,
        &front.keys,
        &k.into_buffer(),
        keys_buf,
    )?;
    let scores = linear(device, &Linear::new(Weight::new(keys)), &q).await?;
    let scores = add(device, &scores, &front.window).await?;
    let weights = Function::new(&Exp, forward)
        .forward(device, (), &mut (), &scores)
        .await?;
    let repeated = norm_blocks::<_, _, Frames, Narrow, Keyed>(&norm_in, device, &x, normed_buf)?;
    let values = linear(device, &Linear::new(Weight::new(repeated)), &layer.v).await?;
    let values = combine(device, &Multiply, &values, &front.values).await?;
    let weighted = linear(device, &Linear::new(Weight::new(values)), &weights).await?;
    let mass = linear(device, &front.masses, &weights).await?;
    let attended = combine(device, &Divide, &weighted, &mass).await?;
    let proj = linear(device, &layer.o_proj, &attended).await?;
    let x = add(device, &x, &proj).await?;
    let normed = Function::new(&layer.post_attention_layernorm, forward)
        .forward(device, (), &mut (), &x)
        .await?;
    let gate_in = linear(device, &layer.gate, &normed).await?;
    let gate = Function::new(&Silu, forward)
        .forward(device, (), &mut (), &gate_in)
        .await?;
    let up = linear(device, &layer.up, &normed).await?;
    let gated = combine(device, &Multiply, &gate, &up).await?;
    let mlp = linear(device, &layer.down, &gated).await?;
    add(device, &x, &mlp).await
}

// ---------------------------------------------------------------------------
// 4-PE fast waveform & front-end helpers
// ---------------------------------------------------------------------------
