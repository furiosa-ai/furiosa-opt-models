//! Qwen3.5 with FP8 weights through the engine's Rust API: what a prompt leaves behind does not
//! depend on how the calls cut it.
//!
//! - A prompt is lines of `key=value`, each of four digits, then the key of its first line. The
//!   model answers with that line's value only if attention reaches back over the whole prompt.
//! - Each shape's last call takes its rows at once, and a second request takes them 32 a call. Then
//!   the first decodes alone, and the second beside another request, which takes another mapping.
//! - Both answer, and the states and the keys and values they leave agree.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_kernels::models::decoder::qwen3_5::States;
use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Tensor, device, host};
use furiosa_opt_std::prelude::{Device, Topology, bf16};

/// The checkpoint at the hub revision this test reads.
const HUB: (&str, &str) = (
    "Qwen/Qwen3.8-27B-FP8",
    "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
);

/// The positions cached before a prompt's last call, and that call's rows.
const SHAPES: [(usize, usize); 19] = [
    (0, 32),
    (0, 33),
    (0, 128),
    (0, 256),
    (0, 257),
    (0, 512),
    (0, 513),
    (0, 973),
    (0, 1024),
    (250, 128),
    (1000, 973),
    (1024, 1024),
    (2500, 500),
    (2872, 128),
    (3738, 1024),
    (7168, 1024),
    (7219, 973),
    (16_300, 100),
    (31_640, 1000),
];

/// Rows of a call of the reference.
const CUT: usize = 32;
/// Digits of a key and of a value.
const DIGITS: usize = 4;
/// The two compared, and one that decodes beside the second.
const REQUESTS: usize = 3;
/// Layers of a period: three recurrent ones, then one that attends.
const PERIOD: usize = 4;
/// The least cosine of what two requests keep of a layer of the first period, and of any. Mappings
/// round apart, more with every layer: 256 rows taken 32 a call and one a call come to 0.966.
const LEAST: [f64; 2] = [0.9997, 0.96];
/// The digit zero, `=` and the end of a line in the checkpoint's tokens.
const ZERO: i32 = 15;
const EQUALS: i32 = 28;
const LINE: i32 = 198;

/// The digits of number `at` of a permutation of the four-digit ones, from `first` by `step`.
fn digits(at: usize, first: usize, step: usize) -> [i32; DIGITS] {
    let number = (first + at * step) % 10_000;
    [1000, 100, 10, 1].map(|unit| ZERO + (number / unit % 10) as i32)
}

/// A prompt of `rows` tokens, and the value of its first line.
fn prompt(rows: usize) -> (Vec<i32>, [i32; DIGITS]) {
    let (key, value) = (
        |line| digits(line, 1234, 7),
        |line| digits(line, 8605, 3571),
    );
    let asked = [&key(0)[..], &[EQUALS]].concat();
    let line = |line| [&key(line)[..], &[EQUALS], &value(line), &[LINE]].concat();
    let mut tokens: Vec<_> = (0..).flat_map(line).take(rows - asked.len() - 1).collect();
    tokens.push(LINE);
    tokens.extend(asked);
    (tokens, value(0))
}

/// The checkpoint's files, fetched into the hub cache once.
fn snapshot() -> PathBuf {
    let (repo, revision) = HUB;
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repo, "--revision", revision, "--quiet"]);
    command.args(["--include", "*.json", "--include", "*.safetensors"]);
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repo} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

/// A model and the caches of its requests.
struct Served {
    device: Device,
    model: CausalLM<device::Dram>,
    caches: Vec<Cache>,
    /// Blocks of a request, and positions of a block.
    blocks: usize,
    block: usize,
}

impl Served {
    fn new(positions: usize) -> Self {
        let checkpoint = Checkpoint::open(snapshot()).unwrap();
        let stored = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
        let chips = stored.spec().chips.try_into().unwrap();
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
        let model = stored.to_device(&mut device).unwrap();
        let specs = model.spec().cache.clone();
        let &cache::Spec::Paged {
            block_size: block, ..
        } = &specs[0]
        else {
            panic!("{:?} is not paged", specs[0]);
        };
        let blocks = positions.div_ceil(block);
        let caches = [REQUESTS * blocks, REQUESTS].into_iter().zip(&specs);
        // Entry 0 of a hybrid decoder's caches holds no request.
        let caches = caches
            .map(|(entries, spec)| Cache::new(&device, spec, entries + 1).unwrap())
            .collect();
        Self {
            device,
            model,
            caches,
            blocks,
            block,
        }
    }

    /// The token after the `rows` of each of `calls`, a request's number, the positions it cached
    /// and its rows.
    async fn call(&mut self, calls: &[(usize, usize, &[i32])]) -> Vec<i32> {
        let ids: Vec<i32> = calls.iter().flat_map(|call| call.2).copied().collect();
        let bytes: Vec<u8> = ids.iter().flat_map(|token| token.to_le_bytes()).collect();
        let ids = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32).unwrap();
        let input = Input::Ids(ids.to_device(&mut self.device).await.unwrap());
        let sequences: Vec<_> = (calls.iter())
            .map(|&(request, past, rows)| {
                let used = (past + rows.len()).div_ceil(self.block);
                let first = 1 + request * self.blocks;
                let entry = request as u32 + 1;
                Sequence {
                    len: rows.len().try_into().unwrap(),
                    past,
                    cache: vec![
                        cache::Table::Paged((first..first + used).map(|id| id as u32).collect()),
                        cache::Table::Recurrent {
                            read: (past > 0).then_some(entry),
                            write: vec![entry],
                        },
                    ],
                    position: Position::Sequential,
                    mask: Mask::Causal,
                    keep: Keep::Last,
                    adapter: None,
                }
            })
            .collect();
        let metadata = self.model.metadata(&sequences, &self.caches).unwrap();
        let metadata = metadata.to_device(&mut self.device).await.unwrap();
        let tokens = self
            .model
            .forward(&mut self.device, &input, &metadata, &mut self.caches)
            .unwrap();
        let tokens = tokens.to_host(&mut self.device).await.unwrap();
        let bytes = tokens.bytes().unwrap().as_chunks::<4>().0;
        bytes.iter().copied().map(i32::from_le_bytes).collect()
    }

    /// `prompt` from position `past` on, `rows` a call; the token after it.
    async fn run(&mut self, request: usize, prompt: &[i32], past: usize, rows: usize) -> i32 {
        let mut last = None;
        for start in (past..prompt.len()).step_by(rows) {
            let call = &prompt[start..prompt.len().min(start + rows)];
            last = self.call(&[(request, start, call)]).await.pop();
        }
        last.unwrap()
    }

    /// The least cosine of what the first two requests keep on the first chip, of the first
    /// period's layers and of all: of a recurrent layer its state and its last rows, and of one
    /// that attends the first `positions`.
    async fn agreement(&mut self, positions: usize) -> [f64; 2] {
        let mut kept: [Vec<Vec<f32>>; 2] = Default::default();
        let floats = |bytes: &[u8]| -> Vec<f32> {
            (bytes.as_chunks::<2>().0.iter())
                .map(|&value| bf16::from_bits(u16::from_le_bytes(value)).to_f32())
                .collect()
        };
        // The states of every layer come first in the recurrent cache, then every layer's rows.
        let mut recurrent = Vec::new();
        for layer in self.caches[1].layers() {
            let layer = layer.to_host(&mut self.device).await.unwrap();
            recurrent.extend_from_slice(layer.bytes().unwrap());
        }
        let entries = self.caches[1].count();
        let layers = self.caches[1].layers().len();
        let states = layers * entries * States::STATE_BYTES;
        for (request, kept) in kept.iter_mut().enumerate() {
            for (first, bytes) in [(0, States::STATE_BYTES), (states, States::ROWS_BYTES)] {
                for layer in 0..layers {
                    let at = first + (layer * entries + request + 1) * bytes;
                    kept.push(floats(&recurrent[at..at + bytes]));
                }
            }
        }
        for layer in self.caches[0].layers() {
            for (request, kept) in kept.iter_mut().enumerate() {
                let first = 1 + request * self.blocks;
                let used = positions.div_ceil(self.block);
                let blocks = layer.slice(first..first + used).unwrap();
                let blocks = blocks.to_host(&mut self.device).await.unwrap();
                let bytes = blocks.bytes().unwrap();
                let row = bytes.len() / used / self.block;
                kept.push(floats(&bytes[..positions * row]));
            }
        }
        // Each kind of thing is listed by period.
        let recurrent = PERIOD - 1;
        let first = |at: usize| match at.checked_sub(2 * layers) {
            Some(attention) => attention == 0,
            None => at % layers < recurrent,
        };
        let mut least = [f64::INFINITY; 2];
        for (at, (one, other)) in kept[0].iter().zip(&kept[1]).enumerate() {
            // A value that is not finite makes the cosine not a number, which no minimum keeps.
            let cosine = cosine(one, other);
            let cosine = if cosine.is_nan() { -1.0 } else { cosine };
            least[1] = least[1].min(cosine);
            if first(at) {
                least[0] = least[0].min(cosine);
            }
        }
        least
    }
}

/// The cosine of two vectors, or not a number if either holds one.
fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        (a.iter().zip(b))
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };
    dot(left, right) / (dot(left, left) * dot(right, right)).sqrt()
}

#[test]
#[ignore = "loads 27B weights; run alone"]
fn a_prompt_leaves_the_same_however_cut() {
    let longest = SHAPES.iter().map(|(past, rows)| past + rows).max();
    let mut served = Served::new(longest.unwrap() + DIGITS);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut wrong = Vec::new();
    runtime.block_on(async {
        let (beside, _) = prompt(CUT);
        served.run(2, &beside, 0, CUT).await;
        let mut decoded = CUT;
        for (past, rows) in SHAPES {
            let (tokens, value) = prompt(past + rows);
            if past > 0 {
                served.run(0, &tokens[..past], 0, CUT).await;
            }
            let mut whole = vec![served.run(0, &tokens, past, rows).await];
            let mut cut = vec![served.run(1, &tokens, 0, CUT).await];
            let prompted = served.agreement(past + rows).await;
            for position in past + rows..past + rows + DIGITS - 1 {
                let last = [whole[whole.len() - 1], cut[cut.len() - 1]];
                whole.extend(served.call(&[(0, position, &last[..1])]).await);
                let calls = [(1, position, &last[1..]), (2, decoded, &[LINE][..])];
                cut.push(served.call(&calls).await[0]);
                decoded += 1;
            }
            let answered = served.agreement(past + rows + DIGITS - 1).await;
            println!(
                "{past}+{rows}: cosines {prompted:.6?} then {answered:.6?}, {whole:?} and {cut:?} for {value:?}"
            );
            let least = [prompted, answered].concat();
            let same = least.iter().zip([LEAST, LEAST].concat()).all(|(&got, least)| got >= least);
            if !same || whole != value || cut != value {
                wrong.push((past, rows));
            }
        }
    });
    assert!(wrong.is_empty(), "{wrong:?} differ");
}
