//! Run verification with the same partition sizes and BF16 rounding as
//! decode. The contractions stage all 128 rows once and process them in
//! register-sized groups. This also permits sharing the causal history
//! across rows when the input page tables have a common prefix.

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
        let attn = &self.self_attn;
        let rest = input.full.rest.extent::<m![Windows]>();
        let x = normalize(device, &self.input_layernorm, rows);
        let q = decode_project(device, &attn.q_proj, &x);
        let (key, value) = Contraction::<Hidden, LocalKv>::pair_rows::<R, _, _, false>(
            device,
            attn.k_proj.weight.tensor(),
            attn.v_proj.weight.tensor(),
            x.view(),
        );
        let k = output::write::<Hidden, LocalKv, R, Chips, 128>(device, &key);
        let v = output::write::<Hidden, LocalKv, R, Chips, 128>(device, &value);
        let query = attn.scatter(device, input, cache, sliding, (q, k, v));
        let result = if sliding {
            Attend::default().sliding_prefill(
                device,
                &query,
                cache,
                &input.sliding,
                input.shared_local_prefix.extent::<m![2]>() != 0,
            )
        } else {
            Attend::default().global_prefill(
                device,
                &query,
                cache,
                &input.full,
                rest,
                input.shared_prefix.extent::<m![2]>() != 0,
            )
        };
        // SAFETY: the local query heads are contiguous in projection order.
        let attended: Rows<R, LocalQuery> = unsafe { result.reshape() };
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
