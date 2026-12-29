//! Use decode partition sizes and BF16 rounding for 32, 64 or 128 rows.
//! Stage the rows once for the contractions. At 128 rows attention can
//! share causal history across queries with a common page-table prefix.

use super::*;

impl<F> Layer<F> {
    pub(super) fn verify_attention<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: &Rows<R>,
        sliding: bool,
    ) -> Rows<R> {
        self.attention_with_query(device, input, cache, rows, sliding, None)
    }

    fn attention_with_query<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: &Rows<R>,
        sliding: bool,
        query: Option<QueryTile>,
    ) -> Rows<R> {
        let attn = &self.self_attn;
        let rest = input.full.rest.extent::<m![Windows]>();
        let x = normalize(device, &self.input_layernorm, rows);
        let q = if let Some(tile) = query {
            let q =
                Contraction::<Hidden, LocalQuery>::prefetched_rows::<R, _>(device, &tile, x.view());
            output::write::<Hidden, LocalQuery, R, Chips, 128>(device, &q)
        } else {
            decode_project(device, &attn.q_proj, &x)
        };
        let (key, value) = Contraction::<Hidden, LocalKv>::pair_rows::<R, _, _, false>(
            device,
            attn.k_proj.weight.tensor(),
            attn.v_proj.weight.tensor(),
            x.view(),
        );
        let k = output::write::<Hidden, LocalKv, R, Chips, 128>(device, &key);
        let v = output::write::<Hidden, LocalKv, R, Chips, 128>(device, &value);
        let query = attn.scatter(device, input, cache, sliding, (q, k, v));
        if const { R::SIZE < 128 } {
            let mut weight = Resident::<LocalQuery, Hidden, Chips>::new();
            let prefetch = |d: &mut Device| attn.load_output::<6>(d, &mut weight, 0);
            let result = if sliding {
                if const { R::SIZE == 64 } {
                    Attend::default()
                        .sliding_prefetched(
                            device,
                            &query,
                            &*cache,
                            &input.sliding,
                            0,
                            None,
                            prefetch,
                        )
                        .0
                } else {
                    Attend::default().prefetched(
                        device,
                        &query,
                        &*cache,
                        &input.sliding,
                        0,
                        prefetch,
                    )
                }
            } else {
                Attend::default().prefetched(device, &query, &*cache, &input.full, rest, prefetch)
            };
            // SAFETY: concatenate local heads without changing projection order.
            let attended: Rows<R, LocalQuery> = unsafe { result.reshape() };
            let y = Contraction::<LocalQuery, Hidden>::prefetched_rows::<R, _>(
                device,
                &weight,
                attended.view(),
            );
            let projected = output::write_switched::<LocalQuery, Hidden, R, Chips, 384>(device, &y);
            return add_shards(device, rows, projected);
        }
        let attended =
            Attention::attend_prefill(device, input, cache, query, sliding, rest, |_| ());
        let projected = decode_project(device, &attn.o_proj, &attended);
        add_shards(device, rows, projected)
    }
}

impl<W: AxisName, L: AxisName> Mlp<W, L> {
    pub(super) fn verify<R: AxisName>(&self, device: &mut Device, x: &Rows<R>) -> Rows<R> {
        let hidden = if const { L::SIZE == LocalShared::SIZE } {
            let (g, u) = Contraction::<Hidden, L>::pair_rows::<R, _, _, true>(
                device,
                self.gate_proj.weight.tensor(),
                self.up_proj.weight.tensor(),
                x.view(),
            );
            // Only the smaller shared gate and up fit together in the VRF.
            let product = output::product::<Hidden, L, R, Chips>(device, &g, &u);
            output::write::<Hidden, L, R, Chips, 128>(device, &product)
        } else {
            let g = Contraction::<Hidden, L>::silu::<R, _, _>(
                device,
                self.gate_proj.weight.tensor(),
                x.view(),
            );
            let u = Contraction::<Hidden, L>::rounded::<R, _, _>(
                device,
                self.up_proj.weight.tensor(),
                x.view(),
            );
            let gate = output::write::<Hidden, L, R, Chips, 288>(device, &g);
            let up = output::write::<Hidden, L, R, Chips, 288>(device, &u);
            Multiply.forward(device, (&gate, &up))
        };
        decode_project(device, &self.down_proj, &hidden)
    }
}

impl Layer<Moe<Routed<Hidden>>> {
    /// Grouped decode keeps the shared projections in DM between
    /// routing and the first expert step. The last expert step starts
    /// the next layer's query before reducing the two local branches.
    pub(super) fn grouped<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: Rows<R>,
        sliding: bool,
        query: QueryTile,
        next: impl FnOnce(&mut Device) -> QueryTile,
    ) -> (Rows<R>, QueryTile) {
        const {
            assert!(matches!(R::SIZE, 32 | 64));
        }
        let skip = self.attention_with_query(device, input, cache, &rows, sliding, Some(query));
        let x = normalize(device, &self.post_attention_layernorm, &skip);
        let shared = &self.mlp.shared_experts;
        let routed = &self.mlp.routed;
        let (ids, weights, (gate, up, down)) = routed.router.route(device, &x, None, |device| {
            (
                load_weight(device, &shared.gate_proj),
                load_weight(device, &shared.up_proj),
                load_weight(device, &shared.down_proj),
            )
        });
        let project = |device: &mut Device| {
            let (g, u) = Contraction::<Hidden, LocalShared>::gate_up_rows::<R, _>(
                device,
                &gate,
                &up,
                x.view(),
            );
            let product = output::product::<Hidden, LocalShared, R, Chips>(device, &g, &u);
            let hidden = output::write::<Hidden, LocalShared, R, Chips, 128>(device, &product);
            let y = Contraction::<LocalShared, Hidden>::prefetched_rows::<R, _>(
                device,
                &down,
                hidden.view(),
            );
            output::write_switched::<LocalShared, Hidden, R, Chips, 384>(device, &y)
        };
        let (local, other, staged) = routed
            .experts
            .grouped::<R, crate::tensor::axis::Eight, _, _, true>(
                device,
                &x,
                &ids,
                &routed.router.order.ranks,
                &weights,
                project,
                next,
            );
        let result = AllReduce::<Parallel<4>>::default().forward(device, (&skip, (&local, &other)));
        (result, staged)
    }

    pub(super) fn verify<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: Rows<R>,
        sliding: bool,
    ) -> Rows<R> {
        let skip = self.verify_attention(device, input, cache, &rows, sliding);
        let expert = normalize(device, &self.post_attention_layernorm, &skip);
        let shared = self.mlp.shared_experts.verify(device, &expert);
        let routed = self.mlp.routed.verify(device, &expert);
        AllReduce::<Parallel<4>>::default().forward(device, (&skip, (&routed, &shared)))
    }
}

impl Layer<Mlp<Dense, DenseLocal>> {
    pub(super) fn verify<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        rows: Rows<R>,
        sliding: bool,
    ) -> Rows<R> {
        let skip = self.verify_attention(device, input, cache, &rows, sliding);
        let x = normalize(device, &self.post_attention_layernorm, &skip);
        let dense = self.mlp.verify(device, &x);
        add_shards(device, &skip, dense)
    }
}
