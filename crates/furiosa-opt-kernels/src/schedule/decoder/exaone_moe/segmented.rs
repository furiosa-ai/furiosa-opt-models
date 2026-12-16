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
type Block<const N: usize, Chunk> = m![{Parts<N>}, Chunk, Hidden];

fn read<R: AxisName, const N: usize, Chunk: AxisName>(
    device: &mut Device,
    rows: &Rows<R>,
    index: usize,
) -> Rows<Chunk> {
    const {
        assert!(R::SIZE == N * Chunk::SIZE);
    }
    let mut chunk = Rows::<Chunk>::new();
    // SAFETY: split the contiguous row axis into consecutive equal pieces.
    unsafe { rows.view().reshape::<Chips, Block<N, Chunk>>() }
        .tile::<Parts<N>, 1, m![{Parts<N>} = 1 # {N}, Chunk, Hidden]>(index)
        .to_hbm_view(&mut device.tdma, chunk.view_mut());
    chunk
}

fn write<R: AxisName, const N: usize, Chunk: AxisName>(
    device: &mut Device,
    rows: &mut Rows<R>,
    index: usize,
    chunk: &Rows<Chunk>,
) {
    const {
        assert!(R::SIZE == N * Chunk::SIZE);
    }
    // SAFETY: each loop iteration fills one disjoint consecutive chunk.
    let target = unsafe { rows.view_mut().reshape::<Chips, Block<N, Chunk>>() }
        .tile::<Parts<N>, 1, m![{Parts<N>} = 1 #{!} {N}, Chunk, Hidden]>(index);
    chunk.view().to_hbm_view(&mut device.tdma, target);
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
        let mut skip = Rows::<R>::new();
        let mut expert = Rows::<R>::new();
        for index in 0..N {
            let chunk = &input.chunks[index];
            let rest = chunk.full.rest.extent::<m![Windows]>();
            let hidden = read::<R, N, Chunk>(device, rows, index);
            let residual = if const { Chunk::SIZE == 128 } {
                self.verify_attention(device, chunk, cache, &hidden, sliding)
            } else {
                self.attend(device, chunk, cache, hidden, sliding, rest, None)
            };
            let normalized = normalize(device, &self.post_attention_layernorm, &residual);
            write::<R, N, Chunk>(device, &mut skip, index, &residual);
            write::<R, N, Chunk>(device, &mut expert, index, &normalized);
        }
        (skip, expert)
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
            let mut ids = Ids::<Chunk, Chips>::new();
            chunk
                .ids
                .view()
                .to_hbm_view(&mut device.tdma, ids.view_mut());
            let embedded = self
                .embed_tokens
                .forward(device, &ids)
                .to_hbm(&mut device.tdma);
            let dense = if const { Chunk::SIZE == 128 } {
                self.layers
                    .dense
                    .verify(device, chunk, &mut cache[0], embedded, true)
            } else {
                self.layers
                    .dense
                    .forward(device, chunk, &mut cache[0], embedded, true, rest)
            };
            write::<R, N, Chunk>(device, &mut rows, index, &dense);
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
                    let x = read::<R, N, Chunk>(device, &normalized, j);
                    let y = layer.mlp.shared_experts.verify(device, &x);
                    write::<R, N, Chunk>(device, &mut out, j, &y);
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
