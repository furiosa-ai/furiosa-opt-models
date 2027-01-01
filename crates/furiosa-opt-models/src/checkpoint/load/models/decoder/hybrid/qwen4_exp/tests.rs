use super::super::tests::{published, read};
use super::*;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Dtype, Tensor};
use std::collections::BTreeMap;

type Root = ForCausalLM<Catalog<host::Storage>, Lookup<host::Storage>>;

const ROOT: &str = "model.language_model";
const H: usize = 2560;
const CHIPS: usize = 4;

/// Layer `at` of a stacked leaf, chip after chip.
fn layer<D: MaterializableScalar, C: M + 'static, E: M + 'static, const N: usize>(
    leaf: &Source<D, C, m![{ Symbol<Depth<N>> }, { E }]>,
    at: usize,
) -> Vec<D> {
    let values = read(leaf, at);
    let values: HostTensor<D, m![{ C }, { E }]> = HostTensor::try_from(values).unwrap();
    values.into_vec()
}

/// A leaf that is no stack, chip after chip.
fn single<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
    leaf: &Source<D, C, E>,
) -> Vec<D> {
    let values = read(leaf, 0);
    let values: HostTensor<D, m![{ C }, { E }]> = HostTensor::try_from(values).unwrap();
    values.into_vec()
}

/// The hidden feature at a place of the four-chip decoder, spelled out: in each half of the
/// features, slice `s` of eight has block `s` and quarter `s % 4` of block `8 + s / 4`.
fn feature(at: usize) -> usize {
    let (half, slice, within) = (at / 1280, at / 160 % 8, at % 160);
    let block = if within < 128 {
        slice * 128 + within
    } else {
        (8 + slice / 4) * 128 + slice % 4 * 32 + within - 128
    };
    half * 1280 + block
}

fn wide(at: usize) -> usize {
    at / H * H + feature(at % H)
}

/// Every tensor of the published four-chip checkpoint is read or declared unused, and the leaves
/// hold its values where the kernels' layouts put them.
#[test]
fn loads_the_published_checkpoint() {
    let Some(checkpoint) = published(
        "Qwen/Qwen3.8-Flash-Next-FP8",
        "236dfdf285828023ca3bcd3f37366c58a3469b13",
    ) else {
        return;
    };
    let source = &checkpoint;
    let model = Loader::new(source).load_at::<Root>("").unwrap();
    let floats = |name: String| source.tensors[&name].view().floats().unwrap();
    let same = |got: &[bf16], want: &dyn Fn(usize) -> f32, what: &str| {
        assert!(!got.is_empty(), "{what}");
        for (at, got) in got.iter().enumerate() {
            assert_eq!(got.to_f32(), want(at), "{what} {at}");
        }
    };
    let body = &model.model.0;
    let (recurrent, attention) = (&body.layers.recurrent, &body.layers.attention);

    let embedding = single(&body.embed_tokens.weight.tensor);
    let stored = floats(format!("{ROOT}.embed_tokens.weight"));
    let last = embedding.len() - H;
    same(
        &embedding[last..],
        &|at| stored[stored.len() - H + feature(at)],
        "the last token's embedding",
    );

    // Recurrent layer 4 is layer 5 of the model, attention layer 1 its layer 7.
    let gate = &recurrent.input_layernorm;
    let name = |leaf: &str| format!("{ROOT}.layers.5.attn_hyper_connection.{leaf}.weight");
    let gain = floats(name("hc_norm"));
    for (at, got) in layer(&gate.hc_norm, 4).into_iter().enumerate() {
        assert_eq!(got, (1.0 + gain[wide(at % (4 * H))]) / 4.0, "gain {at}");
    }
    let rank = floats(name("input_mix_weight_down"));
    let inject = floats(name("block_inject_weight"));
    let down = layer(&gate.input_mix_weight_down, 4);
    same(
        &down[3 * down.len() / CHIPS..],
        &|at| {
            let (block, row, k) = (at / (352 * 80), at / 80 % 352, at % 80);
            let column = wide(block * 80 + k);
            match row {
                0..320 => rank[row * 4 * H + column],
                320..324 => inject[(row - 320) * 4 * H + column],
                _ => 0.0,
            }
        },
        "down",
    );
    let stored = floats(name("input_mix_weight_up"));
    let up = layer(&gate.input_mix_weight_up, 4);
    same(
        &up[..up.len() / CHIPS],
        &|at| match at % 352 {
            column @ 0..320 => stored[wide(at / 352) * 320 + column],
            _ => 0.0,
        },
        "up",
    );

    let mixer = &recurrent.self_attn;
    let name = |leaf: &str| format!("{ROOT}.layers.5.linear_attn.{leaf}");
    let (qkv, z) = (
        floats(name("in_proj_qkv.weight")),
        floats(name("in_proj_z.weight")),
    );
    let [a, b] = ["in_proj_a.weight", "in_proj_b.weight"].map(|leaf| floats(name(leaf)));
    let (bias, log) = (floats(name("dt_bias")), floats(name("A_log")));
    let taps = floats(name("conv1d.weight"));
    let out = floats(name("out_proj.weight"));
    // Queries, keys and values of four key heads and of twelve value heads a chip.
    let channel = |chip: usize, at: usize| match at {
        0..512 => chip * 512 + at,
        512..1024 => 2048 + chip * 512 + at - 512,
        _ => 4096 + chip * 1536 + at - 1024,
    };
    let of = |at: usize, width: usize| (at / width, at % width);
    same(
        &layer(&mixer.in_proj_qkv, 4),
        &|at| {
            let (chip, at) = of(at, 2560 * H);
            qkv[channel(chip, at / H) * H + feature(at % H)]
        },
        "queries, keys and values",
    );
    same(
        &layer(&mixer.in_proj_z, 4),
        &|at| z[at / H * H + feature(at % H)],
        "output gates",
    );
    same(
        &layer(&mixer.in_proj_ba, 4),
        &|at| {
            let (chip, at) = of(at, 256 * H);
            let row = |head: usize| (chip * 12 + head) * H + feature(at % H);
            match at / H {
                head @ 0..12 => a[row(head)],
                head @ 16..28 => b[row(head - 16)],
                _ => 0.0,
            }
        },
        "strengths",
    );
    for (at, got) in layer(&mixer.decay_consts, 4).into_iter().enumerate() {
        let (chip, kind, head) = (at / 32, at / 16 % 2, at % 16);
        let want = match (kind, head) {
            (_, 12..) => 0.0,
            (0, _) => bias[chip * 12 + head],
            _ => -log[chip * 12 + head].exp(),
        };
        assert_eq!(got, want, "decay {at}");
    }
    same(
        &layer(&mixer.conv1d, 4),
        &|at| {
            let (chip, at) = of(at, 5 * 4 * 512);
            let (part, tap) = (at / 2048, at / 512 % 4);
            taps[channel(chip, part * 512 + at % 512) * 4 + tap]
        },
        "taps",
    );
    same(
        &layer(&mixer.out_proj, 4),
        &|at| {
            let (chip, at) = of(at, H * 1536);
            out[feature(at / 1536) * 6144 + chip * 1536 + at % 1536]
        },
        "mixer output",
    );

    let heads = &attention.self_attn;
    let name = |leaf: &str| format!("{ROOT}.layers.7.self_attn.{leaf}.weight");
    let q = floats(name("q_proj"));
    let [k, v] = ["k_proj", "v_proj"].map(|leaf| floats(name(leaf)));
    let (index, out) = (
        floats(name("indexer.index_qk_proj")),
        floats(name("o_proj")),
    );
    same(
        &layer(&heads.in_proj_qg, 1),
        &|at| {
            let (chip, at) = of(at, 4096 * H);
            let (gate, head, coordinate) = (at / H / 2048, at / H / 256 % 8, at / H % 256);
            match head {
                0..6 => {
                    let row = ((chip * 6 + head) * 2 + gate) * 256 + coordinate;
                    q[row * H + feature(at % H)]
                }
                _ => 0.0,
            }
        },
        "queries and gates",
    );
    same(
        &layer(&heads.in_proj_kv, 1),
        &|at| {
            let (chip, at) = of(at, 2048 * H);
            let column = feature(at % H);
            match at / H {
                row @ 0..256 => k[(chip / 2 * 256 + row) * H + column],
                row @ 256..512 => v[(chip / 2 * 256 + row - 256) * H + column],
                row @ 512..1152 => index[(row - 512) * H + column],
                _ => 0.0,
            }
        },
        "key, value and index",
    );
    same(
        &layer(&heads.o_proj, 1),
        &|at| {
            let (chip, at) = of(at, H * 2048);
            match at % 2048 {
                own @ 0..1536 => out[feature(at / 2048) * 6144 + chip * 1536 + own],
                _ => 0.0,
            }
        },
        "attention output",
    );
    let gain = floats(name("q_norm"));
    for (at, got) in layer(&heads.q_norm, 1).into_iter().enumerate() {
        assert_eq!(got, (1.0 + gain[at % 256]) / 16.0, "query gain {at}");
    }

    let mixture = &attention.mlp;
    let name = |leaf: &str| format!("{ROOT}.layers.7.mlp.{leaf}.weight");
    let (router, mix) = (floats(name("gate")), floats(name("shared_expert_gate")));
    let [gate, up, down] =
        ["gate", "up", "down"].map(|leaf| floats(name(&format!("shared_expert.{leaf}_proj"))));
    same(
        &layer(&mixture.side, 1),
        &|at| {
            let (chip, at) = of(at, 1024 * H);
            let column = feature(at % H);
            match at / H {
                row @ 0..512 => router[row * H + column],
                row @ 512..672 => gate[(chip * 160 + row - 512) * H + column],
                row @ 768..928 => up[(chip * 160 + row - 768) * H + column],
                1016.. => mix[column],
                _ => 0.0,
            }
        },
        "router and shared expert",
    );
    same(
        &layer(&mixture.shared_down, 1),
        &|at| {
            let (chip, at) = of(at, H * 160);
            down[feature(at / 160) * 640 + chip * 160 + at % 160]
        },
        "shared expert's output",
    );

    // The weight that a slice's codes and scales make of each output and input.
    let codes = [layer(&mixture.up, 1), layer(&mixture.down, 1)];
    let scales = layer(&mixture.scales, 1);
    let place = |output: usize, input: usize| {
        let (band, output) = (output / 40, output % 40);
        match input {
            0..128 => band * 6400 + output * 128 + input,
            _ => band * 6400 + 5120 + output * 32 + input - 128,
        }
    };
    let inter = |at: usize| match at % 160 {
        own @ 0..128 => at / 160 * 128 + own,
        rest => 512 + at / 160 * 32 + rest - 128,
    };
    for expert in [0, 127, 300, 511] {
        for (side, projection) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let weight = format!("{ROOT}.layers.7.mlp.experts.{expert}.{projection}.weight");
            let grid = floats(format!("{weight}_scale_inv"));
            let view = source.tensors[&weight].view();
            let [rows, columns] = if side < 2 { [640, H] } else { [H, 640] };
            for at in (0..rows * columns).step_by(97) {
                let (output, input) = (at / columns, at % columns);
                let slice = output / 160 * (columns / 160) + input / 160;
                let code = place(output % 160, input % 160);
                let code = match side {
                    2 => codes[1][expert * 640 * H + slice * 25_600 + code],
                    _ => codes[0][expert * 1280 * H + (slice * 2 + side) * 25_600 + code],
                };
                let part = usize::from(input % 160 >= 128);
                let kind = (output % 160 / 40 * 8 + side * 2 + part) * 5 + output % 40 / 8;
                let scale = scales[expert * 10_240 + slice * 160 + kind];
                let (row, column) = match side {
                    2 => (feature(output), inter(input)),
                    _ => (inter(output), feature(input)),
                };
                let stored = super::code(view.data()[row * columns + column]);
                let want = stored.to_f32() * grid[row / 128 * (columns / 128) + column / 128];
                assert_eq!(code.to_f32() * scale, want, "{weight} {output} {input}");
            }
        }
    }

    let name = |leaf: &str| format!("{ROOT}.layers.1.ple.{leaf}.weight");
    let (key, value) = (floats(name("key_proj")), floats(name("value_proj")));
    same(
        &single(&model.lookup.proj),
        &|at| {
            let (chip, at) = of(at, 5 * 640 * H);
            let (side, own) = (at / (640 * H), at / H % 640);
            let row = feature(chip * 640 + own);
            match side {
                4 => value[row * H + at % H],
                _ => key[(side * H + row) * H + at % H],
            }
        },
        "lookup",
    );
    let taps = floats(name("conv1d"));
    for (at, got) in single(&model.lookup.conv1d).into_iter().enumerate() {
        let at = at % (16 * H);
        assert_eq!(got, taps[wide(at % (4 * H)) * 4 + at / (4 * H)], "tap {at}");
    }
}

/// The decoder reads every tensor its checkpoint's modules store, in the shapes their
/// config gives them, and no other.
#[test]
fn reads_every_tensor() {
    let mut stored: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut dense = |name: String, shape: &[usize]| stored.push((name, Dtype::Bf16, shape.into()));
    dense("lm_head.weight".into(), &[248_320, 2560]);
    dense(format!("{ROOT}.embed_tokens.weight"), &[248_320, 2560]);
    let gate = |name: String| {
        [
            ("hc_norm", vec![10_240]),
            ("input_mix_weight_down", vec![320, 10_240]),
            ("input_mix_weight_up", vec![10_240, 320]),
        ]
        .map(|(leaf, shape)| (format!("{name}.{leaf}.weight"), shape))
    };
    for (name, shape) in gate(format!("{ROOT}.hyper_connection_mixer")) {
        dense(name, &shape);
    }
    let mut scaled: Vec<(String, [usize; 2])> = Vec::new();
    for at in 0..48 {
        let layer = format!("{ROOT}.layers.{at}");
        for part in ["attn", "mlp"] {
            let part = format!("{layer}.{part}_hyper_connection");
            dense(format!("{part}.block_inject_weight.weight"), &[4, 10_240]);
            for (name, shape) in gate(part) {
                dense(name, &shape);
            }
        }
        if at % 4 == 3 {
            let mixer = format!("{layer}.self_attn");
            for (leaf, width) in [
                ("q_norm", 256),
                ("k_norm", 256),
                ("indexer.q_layernorm", 128),
                ("indexer.k_layernorm", 128),
            ] {
                dense(format!("{mixer}.{leaf}.weight"), &[width]);
            }
            for (leaf, shape) in [
                ("q_proj", [12_288, 2560]),
                ("k_proj", [512, 2560]),
                ("v_proj", [512, 2560]),
                ("o_proj", [2560, 6144]),
                ("indexer.index_qk_proj", [640, 2560]),
            ] {
                dense(format!("{mixer}.{leaf}.weight"), &shape);
            }
        } else {
            let mixer = format!("{layer}.linear_attn");
            for leaf in ["A_log", "dt_bias"] {
                dense(format!("{mixer}.{leaf}"), &[48]);
            }
            for leaf in ["in_proj_a", "in_proj_b"] {
                dense(format!("{mixer}.{leaf}.weight"), &[48, 2560]);
            }
            dense(format!("{mixer}.conv1d.weight"), &[10_240, 1, 4]);
            dense(format!("{mixer}.norm.weight"), &[128]);
            for (leaf, shape) in [
                ("in_proj_qkv", [10_240, 2560]),
                ("in_proj_z", [6144, 2560]),
                ("out_proj", [2560, 6144]),
            ] {
                dense(format!("{mixer}.{leaf}.weight"), &shape);
            }
        }
        let mlp = format!("{layer}.mlp");
        dense(format!("{mlp}.gate.weight"), &[512, 2560]);
        dense(format!("{mlp}.shared_expert_gate.weight"), &[1, 2560]);
        for leaf in ["gate_proj", "up_proj"] {
            dense(format!("{mlp}.shared_expert.{leaf}.weight"), &[640, 2560]);
        }
        dense(
            format!("{mlp}.shared_expert.down_proj.weight"),
            &[2560, 640],
        );
        for expert in 0..512 {
            for (leaf, shape) in [
                ("gate_proj", [640, 2560]),
                ("up_proj", [640, 2560]),
                ("down_proj", [2560, 640]),
            ] {
                scaled.push((format!("{mlp}.experts.{expert}.{leaf}"), shape));
            }
        }
    }
    let lookup = format!("{ROOT}.layers.1.ple");
    for leaf in ["norm_key", "norm_query", "norm_conv"] {
        dense(format!("{lookup}.{leaf}.weight"), &[10_240]);
    }
    dense(format!("{lookup}.conv1d.weight"), &[10_240, 1, 4]);
    dense(
        format!("{lookup}.ple_embedding.ngram_embedding.weight_scale"),
        &[1],
    );
    dense(format!("{lookup}.key_proj.weight"), &[10_240, 2560]);
    dense(format!("{lookup}.value_proj.weight"), &[2560, 2560]);
    for (name, shape) in scaled {
        stored.push((format!("{name}.weight"), Dtype::F8E4M3, shape.into()));
        let grid = shape.map(|side| side / 128).into();
        stored.push((format!("{name}.weight_scale_inv"), Dtype::Bf16, grid));
    }

    // Tensors of one shape share their bytes: the experts alone store 120 GB.
    let mut zeros: BTreeMap<(usize, Vec<usize>), Tensor<host::Storage>> = BTreeMap::new();
    let tensors = stored.into_iter().map(|(name, dtype, shape)| {
        let tensor = zeros
            .entry((dtype.size(), shape.clone()))
            .or_insert_with(|| {
                let bytes = vec![0; shape.iter().product::<usize>() * dtype.size()];
                Tensor::<host::Storage>::from_bytes(bytes, shape, dtype).unwrap()
            });
        (name, tensor.clone())
    });
    let mut checkpoint = Checkpoint {
        tensors: tensors.collect(),
        ..Default::default()
    };
    Loader::new(&checkpoint).load_at::<Root>("").unwrap();

    let taken = format!("{ROOT}.layers.47.mlp.shared_expert.down_proj.weight");
    let tensor = checkpoint.tensors.remove(&taken).unwrap();
    let missing = Loader::new(&checkpoint).load_at::<Root>("").err().unwrap();
    assert!(
        matches!(&missing, Error::Missing(names) if names.contains(&taken)),
        "{missing:?}"
    );
    checkpoint.tensors.insert(taken, tensor.clone());
    checkpoint.tensors.insert(format!("{ROOT}.extra"), tensor);
    let unread = Loader::new(&checkpoint).load_at::<Root>("").err().unwrap();
    assert!(matches!(unread, Error::Unexpected(_)), "{unread:?}");
}

/// An update of the table that the host looks up is refused, not dropped.
#[test]
fn refuses_an_update_of_the_host_table() {
    type Update = Root;
    let name = format!("{ROOT}.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
    let scale = Tensor::<host::Storage>::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
    let update = Checkpoint {
        tensors: [(name.clone(), scale)].into(),
        ..Default::default()
    };
    let refused = Update::load(&mut Loader::delta(&update)).err().unwrap();
    assert!(
        matches!(&refused, Error::Unexpected(names) if names.contains(&name)),
        "{refused:?}"
    );
}
