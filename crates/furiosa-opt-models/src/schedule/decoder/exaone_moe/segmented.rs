//! Combine consecutive prefill chunks for expert dispatch. Attention remains in
//! causal order, so each chunk can read all earlier KV rows.

use super::*;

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
fn normalize_chunks<R: AxisName, const N: usize, Chunk: AxisName>(
    device: &mut Device,
    norm: &Norm<Hidden>,
    input: &Rows<R>,
    mut last: impl FnMut(&mut Device),
) -> Rows<R> {
    let mut output = Rows::<R>::new();
    for index in 0..N {
        let hidden = read::<R, N, Chunk, Hidden>(input, index);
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
    fn chunk_attention<R: AxisName, K: AxisName, const N: usize, Chunk: AxisName>(
        &self,
        device: &mut Device,
        input: &Segmented<K, N, Chunk>,
        cache: &mut Pool,
        rows: &Rows<R>,
        sliding: bool,
    ) -> (Rows<R>, Rows<R>) {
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
            let normalized =
                normalize_chunks::<R, N, Chunk>(device, &self.input_layernorm, rows, |device| {
                    attn.q_proj
                        .weight
                        .tensor()
                        .view()
                        .to_dm_view(&mut device.tdma, weight.view_mut())
                });
            let (queries, keys, values) =
                linear::rows::qkv::<Hidden, LocalKv, LocalQuery, Tile, Chips, R>(
                    device,
                    &weight,
                    attn.k_proj.weight.tensor(),
                    attn.v_proj.weight.tensor(),
                    &normalized,
                );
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
                    if index + 1 == N {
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
            let projected = linear::rows::prefetched::<LocalQuery, Hidden, Tile, Chips, R>(
                device, &weight, &attended,
            );
            let skip = add_shards(device, rows, projected);
            let expert = normalize_chunks::<R, N, Chunk>(
                device,
                &self.post_attention_layernorm,
                &skip,
                |_| (),
            );
            (skip, expert)
        } else {
            let mut skip = Rows::<R>::new();
            let mut expert = Rows::<R>::new();
            for index in 0..N {
                let chunk = &input.chunks[index];
                let hidden = read::<R, N, Chunk, Hidden>(rows, index);
                let residual = self.verify_attention(device, chunk, cache, &hidden, sliding);
                let normalized = normalize(device, &self.post_attention_layernorm, &residual);
                write::<R, N, Chunk, Hidden>(device, &mut skip, index, &residual);
                write::<R, N, Chunk, Hidden>(device, &mut expert, index, &normalized);
            }
            (skip, expert)
        }
    }
}

impl Model<Routed<Hidden>> {
    fn segmented<R: AxisName, K: AxisName, const N: usize, Chunk: AxisName>(
        &self,
        device: &mut Device,
        input: &Segmented<K, N, Chunk>,
        cache: &mut Cache,
    ) -> Rows<K> {
        let mut rows = Rows::<R>::new();
        for index in 0..N {
            let chunk = &input.chunks[index];
            let rest = chunk.full.rest.extent::<m![Windows]>();
            let embedded = self.embed_tokens.forward(device, &chunk.ids);
            let dense = if const { Chunk::SIZE == 128 } {
                self.layers
                    .dense
                    .verify(device, chunk, &mut cache[0], embedded, true)
            } else {
                self.layers
                    .dense
                    .forward(device, chunk, &mut cache[0], embedded, true, rest)
            };
            write::<R, N, Chunk, Hidden>(device, &mut rows, index, &dense);
        }
        for i in 1..DEPTH {
            let layer = &self.layers.sparse[i - 1];
            let (skip, normalized) =
                layer.chunk_attention(device, input, &mut cache[i], &rows, i % 4 != 3);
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
            rows = AllReduce::<Parallel<4>>::default().forward(device, (&skip, (&routed, &shared)));
        }
        let selected: Rows<K> = Gather.forward(device, (&rows, &input.keep));
        normalize(device, &self.norm, &selected)
    }
}

impl<H, K: AxisName, const N: usize, Chunk: AxisName>
    crate::Module<&Segmented<K, N, Chunk>, (), &mut Cache> for ForCausalLM<Routed<Hidden>, H>
where
    H: for<'a> Op<&'a Rows<K>, Output = Tokens<K>>,
{
    type Output = Tokens<K>;
    fn forward(
        &self,
        device: &mut Device,
        _: (),
        cache: &mut Cache,
        input: &Segmented<K, N, Chunk>,
    ) -> Tokens<K> {
        const {
            assert!((matches!(N, 2 | 4) && Chunk::SIZE == 256) || (N == 8 && Chunk::SIZE == 128));
        }
        let selected = if const { N >= 4 } {
            self.model
                .segmented::<crate::tensor::axis::Rows<1024>, _, N, Chunk>(device, input, cache)
        } else {
            self.model
                .segmented::<crate::tensor::axis::Rows<512>, _, N, Chunk>(device, input, cache)
        };
        self.lm_head.forward(device, &selected)
    }
}
