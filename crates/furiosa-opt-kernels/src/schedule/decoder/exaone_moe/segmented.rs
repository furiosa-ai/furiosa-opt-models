//! Combine consecutive prefill chunks for expert dispatch. Attention remains in
//! causal order, so each chunk can read all earlier KV rows. For two or four
//! 256-row chunks the residual stays split by row across sparse layers.
//! All other schedules retain the full residual on each chip.

use super::*;
use crate::ops::collective::ReduceScatter;

/// Select each chip's consecutive band of a replicated residual once,
/// after the first dense layer.
fn partition<R: AxisName, Skip: AxisName>(device: &mut Device, rows: Rows<R>) -> Rows<Skip> {
    const { assert!(Skip::SIZE == R::SIZE || Skip::SIZE * 4 == R::SIZE) }
    if const { Skip::SIZE == R::SIZE } {
        // SAFETY: the row count is unchanged on the replicated schedules.
        return unsafe { rows.reshape() };
    }
    let mut local = Rows::<Skip>::new();
    // SAFETY: expose four consecutive bands in the same row-major order.
    unsafe { rows.view().reshape::<m![4], m![{ Chips }, Skip, Hidden]>() }
        .to_hbm_view(&mut device.tdma, local.view_mut());
    local
}

/// Collect the residual only for the last layer's selected-row gather.
fn reassemble<R: AxisName, Skip: AxisName>(device: &mut Device, rows: Rows<Skip>) -> Rows<R> {
    const { assert!(Skip::SIZE == R::SIZE || Skip::SIZE * 4 == R::SIZE) }
    if const { Skip::SIZE == R::SIZE } {
        // SAFETY: the row count is unchanged on the replicated schedules.
        return unsafe { rows.reshape() };
    }
    let mut full = HbmTensor::<bf16, m![4], m![{ Chips }, Skip, Hidden]>::new();
    rows.view().to_hbm_view(&mut device.tdma, full.view_mut());
    // SAFETY: adjacent bands in chip order restore the original rows.
    unsafe { full.reshape() }
}

#[derive(Clone, Debug)]
struct Part<const N: usize>;
impl<const N: usize> AxisName for Part<N> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = N;
}
type Parts<const N: usize> = Symbol<Part<N>>;
type Block<const N: usize, Chunk, W = Hidden> = m![{Parts<N>}, Chunk, W];

fn read<R: AxisName, const N: usize, Chunk: AxisName, W: AxisName>(
    rows: &Rows<R, W>,
    index: usize,
) -> Rows<Chunk, W> {
    const {
        assert!(R::SIZE == N * Chunk::SIZE);
    }
    // SAFETY: each chunk is read-only and borrows a contiguous span
    // of the input. All consumers finish before the next layer.
    unsafe {
        rows.view()
            .reshape::<Chips, Block<N, Chunk, W>>()
            .tile::<Parts<N>, 1, m![{Parts<N>} = 1 # {N}, Chunk, W]>(index)
            .reshape::<Chips, m![Chunk, W]>()
            .alias()
    }
}

fn write<R: AxisName, const N: usize, Chunk: AxisName, W: AxisName>(
    device: &mut Device,
    rows: &mut Rows<R, W>,
    index: usize,
    chunk: &Rows<Chunk, W>,
) {
    const {
        assert!(R::SIZE == N * Chunk::SIZE);
    }
    // SAFETY: each loop iteration fills one disjoint consecutive chunk.
    let target = unsafe { rows.view_mut().reshape::<Chips, Block<N, Chunk, W>>() }
        .tile::<Parts<N>, 1, m![{Parts<N>} = 1 #{!} {N}, Chunk, W]>(index);
    chunk.view().to_hbm_view(&mut device.tdma, target);
}

/// Write consecutive normalized tiles into the full projection input.
/// Stage the next weight while normalizing the last chunk.
fn normalize_chunks<R: AxisName, const N: usize, Chunk: AxisName, Skip: AxisName>(
    device: &mut Device,
    norm: &Norm<Hidden>,
    input: &Rows<Skip>,
    mut last: impl FnMut(&mut Device),
) -> Rows<R> {
    if const { Skip::SIZE != R::SIZE } {
        const { assert!(Skip::SIZE * 4 == R::SIZE) }
        // Each chip normalizes only its own complete rows. Gather the
        // normalized result into the input of the next projection.
        let (x, ()) = normalize_prefill(device, norm, input, last);
        let mut output = HbmTensor::<bf16, m![4], m![{ Chips }, Skip, Hidden]>::new();
        x.view().to_hbm_view(&mut device.tdma, output.view_mut());
        // SAFETY: consecutive bands concatenate in chip order.
        return unsafe { output.reshape() };
    }
    let mut output = Rows::<R>::new();
    for index in 0..N {
        let hidden = read::<Skip, N, Chunk, Hidden>(input, index);
        let (x, ()) = normalize_prefill(device, norm, &hidden, |device| {
            if index + 1 == N {
                last(device);
            }
        });
        // SAFETY: each tile fills one disjoint span of consecutive rows.
        let target = unsafe { output.view_mut().reshape::<Chips, Block<N, Chunk>>() }
            .tile::<Parts<N>, 1, m![{Parts<N>} = 1 #{!} {N}, Chunk, Hidden]>(index);
        x.view().to_hbm_view(&mut device.tdma, target);
    }
    output
}

impl<F> Layer<F> {
    fn chunk_attention<
        R: AxisName,
        K: AxisName,
        const N: usize,
        Chunk: AxisName,
        Skip: AxisName,
    >(
        &self,
        device: &mut Device,
        input: &Segmented<K, N, Chunk>,
        cache: &mut Pool,
        rows: &Rows<Skip>,
        sliding: bool,
    ) -> Rows<Skip> {
        const {
            assert!(matches!(Chunk::SIZE, 128 | 256));
        }
        if const { Chunk::SIZE == 256 } {
            // The projections use only this layer's input. Reuse one QKV
            // weight load over all chunks with the same 128-row contractions.
            // Cache updates and attention still run in causal chunk order.
            type Tile = crate::tensor::axis::Rows<128>;
            let attn = &self.self_attn;
            let mut weight = linear::rows::Weight::<Hidden, LocalQuery, Tile, Chips>::new();
            let stage = |device: &mut Device| {
                attn.q_proj
                    .weight
                    .tensor()
                    .view()
                    .to_dm_view(&mut device.tdma, weight.view_mut())
            };
            let key = attn.k_proj.weight.tensor();
            let value = attn.v_proj.weight.tensor();
            let (queries, keys, values) = if const { N == 4 && Skip::SIZE == 256 } {
                type Band = crate::tensor::axis::Rows<512>;
                let (x, ()) = normalize_prefill(device, &self.input_layernorm, rows, stage);
                let x: Rows<Skip> = x.to_hbm(&mut device.tdma);
                let gather = |device: &mut Device, i: usize| -> Rows<Band> {
                    let mut dest = HbmTensor::<bf16, m![4], m![{ Chips }, Tile, Hidden]>::new();
                    // SAFETY: i selects one of two disjoint halves of each chip's row band.
                    unsafe { x.view().reshape::<Chips, m![{Parts<2>},Tile,Hidden]>() }
                        .tile::<Parts<2>, 1, m![{Parts<2>}=1 # 2,Tile,Hidden]>(i)
                        .to_hbm_view(&mut device.tdma, dest.view_mut());
                    // SAFETY: concatenate the four tiles in chip order.
                    unsafe { dest.reshape() }
                };
                let first = gather(device, 0);
                linear::rows::qkv_bands::<Hidden, LocalKv, LocalQuery, Tile, Chips, R, Band>(
                    device,
                    &weight,
                    key,
                    value,
                    &first,
                    |device| gather(device, 1),
                )
            } else {
                let normalized = normalize_chunks::<R, N, Chunk, Skip>(
                    device,
                    &self.input_layernorm,
                    rows,
                    stage,
                );
                linear::rows::qkv::<Hidden, LocalKv, LocalQuery, Tile, Chips, R>(
                    device,
                    &weight,
                    key,
                    value,
                    &normalized,
                )
            };
            // The output projection can likewise share one weight transfer
            // once every causal attention result is available.
            let mut attended = Rows::<R, LocalQuery>::new();
            let mut weight = linear::rows::Weight::<LocalQuery, Hidden, Tile, Chips>::new();
            for index in 0..N {
                let chunk = &input.chunks[index];
                let rest = chunk.full.rest.extent::<m![Windows]>();
                let projected = (
                    read::<R, N, Chunk, LocalQuery>(&queries, index),
                    read::<R, N, Chunk, LocalKv>(&keys, index),
                    read::<R, N, Chunk, LocalKv>(&values, index),
                );
                let query = attn.scatter(device, chunk, cache, sliding, projected);
                let prefetch = |device: &mut Device| {
                    if N == 4 && index >= N - 2 {
                        // Each slice holds 192 output rows. Read half
                        // during each of the final two attention chunks,
                        // preserving the resident weight layout.
                        attn.o_proj
                            .weight
                            .tensor()
                            .view()
                            .tile::<
                                m![Hidden % 192 / 96],
                                1,
                                m![Hidden / 192, Hidden % 192 / 96 = 1 # 2, Hidden % 96, LocalQuery],
                            >(index - (N - 2))
                            .to_dm_view(
                                &mut device.tdma,
                                weight.view_mut().tile::<
                                    m![Hidden % 192 / 96],
                                    1,
                                    m![Hidden % 192 / 96 = 1 #{!} 2, Hidden % 96, LocalQuery % 256],
                                >(index - (N - 2)),
                            );
                    } else if N != 4 && index + 1 == N {
                        attn.o_proj
                            .weight
                            .tensor()
                            .view()
                            .to_dm_view(&mut device.tdma, weight.view_mut());
                    }
                };
                let output =
                    Attention::attend_prefill(device, chunk, cache, query, sliding, rest, prefetch);
                write::<R, N, Chunk, LocalQuery>(device, &mut attended, index, &output);
            }
            if const { N == 4 && Skip::SIZE == 256 } {
                type Band = crate::tensor::axis::Rows<512>;
                let (first, second) =
                    linear::rows::project_bands::<LocalQuery, Hidden, Tile, Chips, R, Band, _>(
                        device,
                        &weight,
                        &attended,
                        |device, x| ReduceScatter::<Band>::send(device, x),
                    );
                return ReduceScatter::<Band>::complete(device, rows, first, second);
            }
            let projected = linear::rows::prefetched::<LocalQuery, Hidden, Tile, Chips, R>(
                device, &weight, &attended,
            );
            if const { Skip::SIZE != R::SIZE } {
                ReduceScatter::<R>(PhantomData).forward(device, (rows, projected))
            } else {
                // SAFETY: both row counts agree on this path.
                add_shards(device, rows, unsafe { projected.reshape() })
            }
        } else {
            let mut skip = Rows::<Skip>::new();
            for index in 0..N {
                let chunk = &input.chunks[index];
                let hidden = read::<Skip, N, Chunk, Hidden>(rows, index);
                let residual = self.verify_attention(device, chunk, cache, &hidden, sliding);
                write::<Skip, N, Chunk, Hidden>(device, &mut skip, index, &residual);
            }
            skip
        }
    }
}

impl Model<Routed<Hidden>> {
    fn segmented<R: AxisName, K: AxisName, const N: usize, Chunk: AxisName, Skip: AxisName>(
        &self,
        device: &mut Device,
        input: &Segmented<K, N, Chunk>,
        cache: &mut Cache,
    ) -> Rows<K> {
        const {
            assert!(R::SIZE == N * Chunk::SIZE);
            assert!(Skip::SIZE == R::SIZE || (Chunk::SIZE == 256 && 4 * Skip::SIZE == R::SIZE));
        }
        let mut rows = Rows::<R>::new();
        let first = &self.layers.dense;
        for index in 0..N {
            let chunk = &input.chunks[index];
            let embedded = self.embed_tokens.forward(device, &chunk.ids);
            let dense = if const { Chunk::SIZE == 128 } {
                first.verify(device, chunk, &mut cache[0], embedded, true)
            } else {
                embedded
            };
            write::<R, N, Chunk, Hidden>(device, &mut rows, index, &dense);
        }
        let mut rows = if const { Chunk::SIZE == 256 } {
            // As in the sparse layers, share the QKV and output projections
            // while updating KV and attending in causal chunk order. The
            // input embeddings are still replicated at this point.
            let rows = first.chunk_attention::<R, K, N, Chunk, R>(
                device,
                input,
                &mut cache[0],
                &rows,
                true,
            );
            // Reuse each dense MLP weight slab across all 128-row tiles,
            // then reduce directly into the first residual bands.
            let normalized = normalize_chunks::<R, N, Chunk, R>(
                device,
                &first.post_attention_layernorm,
                &rows,
                |_| (),
            );
            let updates = first.mlp.forward(device, &normalized);
            let prior = partition::<R, Skip>(device, rows);
            ReduceScatter::<R>(PhantomData).forward(device, (&prior, updates))
        } else {
            partition::<R, Skip>(device, rows)
        };
        for i in 1..DEPTH {
            let layer = &self.layers.sparse[i - 1];
            let skip = layer.chunk_attention::<R, K, N, Chunk, Skip>(
                device,
                input,
                &mut cache[i],
                &rows,
                i % 4 != 3,
            );
            rows = if const { N == 4 && Skip::SIZE == 256 } {
                // The shared gate and up contractions for even tiles run during
                // the second gather. The router scores only this rank's rows.
                type Tile = crate::tensor::axis::Rows<128>;
                let (local, ()) =
                    normalize_prefill(device, &layer.post_attention_layernorm, &skip, |_| ());
                let x: Rows<Skip> = local.to_hbm(&mut device.tdma);
                let expert = &layer.mlp.shared_experts;
                let (normalized, shared) =
                    linear::rows::gated_bands::<Hidden, LocalShared, Tile, Chips, R, Skip>(
                        device,
                        expert.gate_proj.weight.tensor(),
                        expert.up_proj.weight.tensor(),
                        expert.down_proj.weight.tensor(),
                        &x,
                    );
                layer
                    .mlp
                    .routed
                    .sharded_prefill(device, &x, &normalized.unwrap(), &shared, &skip)
            } else {
                let normalized = normalize_chunks::<R, N, Chunk, Skip>(
                    device,
                    &layer.post_attention_layernorm,
                    &skip,
                    |_| (),
                );
                let routed = if const { R::SIZE == 1024 } {
                    if const { Chunk::SIZE == 128 } {
                        layer
                            .mlp
                            .routed
                            .long_with_rounding::<R, true>(device, &normalized)
                    } else {
                        layer.mlp.routed.long(device, &normalized)
                    }
                } else {
                    layer.mlp.routed.forward(device, &normalized)
                };
                let shared = if const { Chunk::SIZE == 128 } {
                    let mut out = Rows::<R>::new();
                    for j in 0..N {
                        let x = read::<R, N, Chunk, Hidden>(&normalized, j);
                        let y = layer.mlp.shared_experts.verify(device, &x);
                        write::<R, N, Chunk, Hidden>(device, &mut out, j, &y);
                    }
                    out
                } else {
                    layer.mlp.shared_experts.forward(device, &normalized)
                };
                if const { Skip::SIZE != R::SIZE } {
                    ReduceScatter::<R>(PhantomData).forward(device, (&skip, (&routed, &shared)))
                } else {
                    // SAFETY: the full rows remain replicated on the other schedules.
                    let prior: Rows<R> = unsafe { skip.reshape() };
                    let out = AllReduce::<Parallel<4>>::default()
                        .forward(device, (&prior, (&routed, &shared)));
                    unsafe { out.reshape() }
                }
            };
        }
        let rows = reassemble::<R, Skip>(device, rows);
        let selected: Rows<K> = Gather.forward(device, (&rows, &input.keep));
        normalize(device, &self.norm, &selected)
    }
}

impl<H, K: AxisName, const N: usize, Chunk: AxisName>
    crate::Module<(&Segmented<K, N, Chunk>, &mut Cache)> for ForCausalLM<Routed<Hidden>, H>
where
    H: for<'a> Module<&'a Rows<K>, Output = Tokens<K>>,
{
    type Output = Tokens<K>;
    fn forward(
        &self,
        device: &mut Device,
        (input, cache): (&Segmented<K, N, Chunk>, &mut Cache),
    ) -> Tokens<K> {
        const {
            assert!((matches!(N, 2 | 4) && Chunk::SIZE == 256) || (N == 8 && Chunk::SIZE == 128));
        }
        type Full = crate::tensor::axis::Rows<1024>;
        type Short = crate::tensor::axis::Rows<512>;
        type Quarter = crate::tensor::axis::Rows<128>;
        let selected = if const { N == 4 } {
            self.model
                .segmented::<Full, _, N, Chunk, Chunk>(device, input, cache)
        } else if const { N >= 4 } {
            self.model
                .segmented::<Full, _, N, Chunk, Full>(device, input, cache)
        } else {
            self.model
                .segmented::<Short, _, N, Chunk, Quarter>(device, input, cache)
        };
        self.lm_head.forward(device, &selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::runtime::launch;

    #[derive(Clone, Debug)]
    struct Quarter<R>(PhantomData<R>);

    impl<R: AxisName> AxisName for Quarter<R> {
        const NAME: Ident = Ident::new("Quarter");
        const SIZE: usize = R::SIZE / 4;
    }

    type Host<R> = m![{ Chips }, R, Hidden];

    type Full = crate::tensor::axis::Rows<1024>;
    type Band = crate::tensor::axis::Rows<256>;
    type Tile = crate::tensor::axis::Rows<128>;
    type Gate = Rows<LocalShared>;
    type Down = Rows<Hidden, LocalShared>;

    #[device(chip = 4)]
    fn shared_bands(
        device: &mut Device,
        local: Rows<Band>,
        gate: &Gate,
        up: &Gate,
        down: &Down,
    ) -> (Rows<Full>, Rows<Full>, Rows<Full>) {
        let (full, shared) =
            linear::rows::gated_bands::<Hidden, LocalShared, Tile, Chips, Full, Band>(
                device, gate, up, down, &local,
            );
        let input: Rows<Full> = reassemble(device, local);
        let reference = linear::rows::gated_down::<Hidden, LocalShared, Tile, Chips, Full>(
            device, gate, up, down, &input,
        );
        (full.unwrap(), shared, reference)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn shared_projection_preserves_routing_rows_and_local_results() {
        let mut device = crate::tests::open(shared_bands.topology());
        let values = |i: usize| {
            let code = (i * 29 + (i / Hidden::SIZE) * 43) % 1031;
            bf16::from_f32(code as f32 / 4096.0 - 0.125)
        };
        let local: Rows<Band> =
            HostTensor::<bf16, Host<Band>>::from_vec((0..Full::SIZE * Hidden::SIZE).map(values))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let weights = 4 * LocalShared::SIZE * Hidden::SIZE;
        let gate: Gate =
            HostTensor::<bf16, Host<LocalShared>>::from_vec((0..weights).map(|i| values(i + 11)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let up: Gate =
            HostTensor::<bf16, Host<LocalShared>>::from_vec((0..weights).map(|i| values(i + 41)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let down: Down = HostTensor::<bf16, m![{ Chips }, Hidden, LocalShared]>::from_vec(
            (0..weights).map(|i| values(i + 131)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let (full, shared, reference) =
            launch(shared_bands, (&mut device, local, &gate, &up, &down))
                .await
                .unwrap();
        let rows = full
            .to_host::<Host<Full>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(
                row.to_bits(),
                values(index % (Full::SIZE * Hidden::SIZE)).to_bits(),
                "gathered element {index}"
            );
        }
        let actual = shared
            .to_host::<Host<Full>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let expected = reference
            .to_host::<Host<Full>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "shared element {index}");
        }
    }

    #[device(chip = 4)]
    fn residuals<R: AxisName>(
        device: &mut Device,
        prior: Rows<R>,
        routed: &Rows<R>,
        shared: &Rows<R>,
    ) -> (Rows<R>, Rows<R>) {
        let full = AllReduce::<Parallel<4>>::default().forward(device, (&prior, (routed, shared)));
        let local = partition::<R, Quarter<R>>(device, prior);
        let update = ReduceScatter::<R>(PhantomData).forward(device, (&local, (routed, shared)));
        (full, reassemble(device, update))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn consecutive_row_bands_match_replicated_residuals() {
        let mut device = crate::tests::open(residuals.topology());
        check::<crate::tensor::axis::Rows<512>>(&mut device).await;
        check::<crate::tensor::axis::Rows<1024>>(&mut device).await;
    }

    async fn check<R: AxisName>(device: &mut Device) {
        let rows = |chip_stride: usize, seed: usize| {
            let cells = R::SIZE * Hidden::SIZE;
            HostTensor::<bf16, Host<R>>::from_vec((0..4 * cells).map(|i| {
                let x = (i % cells * seed + i / cells * chip_stride) % 1021;
                bf16::from_f32(x as f32 / 256.0 - 2.0)
            }))
        };
        let prior: Rows<R> = rows(0, 11).to_hbm(&mut device.pdma).await.unwrap();
        let routed = rows(71, 29).to_hbm(&mut device.pdma).await.unwrap();
        let shared = rows(173, 17).to_hbm(&mut device.pdma).await.unwrap();
        let (full, sharded) = launch(residuals, (&mut *device, prior, &routed, &shared))
            .await
            .unwrap();
        let expected = full
            .to_host::<Host<R>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let actual = sharded
            .to_host::<Host<R>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, (a, b)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "residual element {index}");
        }
    }
}
