//! End-to-end greedy generation on four RNGD chips. The input JSON holds an array
//! of {batch, prompt, prompt_ids, output_tokens}. Timing includes all transfers.
use furiosa_opt_models::decoder::{
    Batch, Cache, History, Input, Keep, Mask, Options, Position, Sequence, cache,
};
use furiosa_opt_models::{Checkpoint, Decoder, Dtype, Hbm, Tensor};
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, Topology};
use serde_json::{Value, json};
use std::{env, fs, path::PathBuf, time::Instant};

async fn prefill(
    device: &mut Device,
    model: &Decoder,
    cache: &Cache,
    blocks: &[Vec<u32>],
    cached: usize,
    ids: &[i32],
    keep: Keep,
) -> HbmBuffer {
    let width = ids.len() / blocks.len();
    assert_eq!(ids.len(), width * blocks.len());
    let spans: Vec<_> = blocks
        .iter()
        .map(|pages| Span {
            pages,
            cached,
            len: width,
        })
        .collect();
    let tokens = upload(device, ids).await;
    submit(device, model, cache, &spans, &tokens, keep).await
}

struct Span<'a> {
    pages: &'a Vec<u32>,
    cached: usize,
    len: usize,
}

async fn upload(device: &mut Device, ids: &[i32]) -> HbmBuffer {
    let bytes = bytemuck::cast_slice::<i32, u8>(ids).repeat(4);
    HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn submit(
    device: &mut Device,
    model: &Decoder,
    cache: &Cache,
    spans: &[Span<'_>],
    tokens: &HbmBuffer,
    keep: Keep,
) -> HbmBuffer {
    let batch = Batch {
        input: Input::Ids(Tensor::<Hbm>::new(
            tokens.alias(..).unwrap(),
            vec![spans.iter().map(|s| s.len).sum()],
            Dtype::I32,
        )),
        position: Position::Sequential,
        sequences: spans
            .iter()
            .map(|span| Sequence {
                len: span.len,
                history: History {
                    tokens: span.cached,
                    groups: vec![cache::Slot::Paged(span.pages.clone())],
                },
                mask: Mask::Causal,
                keep,
                adapter: None,
            })
            .collect(),
    };
    model
        .forward(device, cache, &batch)
        .await
        .unwrap()
        .into_buffer()
}

async fn read_ids(device: &mut Device, output: &HbmBuffer, output_rows: usize) -> Vec<i32> {
    let mut host = vec![0i32; 4 * output_rows];
    output
        .to_host(&mut device.pdma)
        .output(bytemuck::cast_slice_mut::<i32, u8>(&mut host))
        .await
        .unwrap();
    for replica in host.chunks_exact(output_rows).skip(1) {
        assert_eq!(
            replica,
            &host[..output_rows],
            "chips disagreed on the selected tokens"
        );
    }
    host.truncate(output_rows);
    assert!(host.iter().all(|id| (0..153600).contains(id)));
    host
}

async fn generate(
    device: &mut Device,
    model: &Decoder,
    prompts: &[Vec<i32>],
    count: usize,
    chunk: usize,
    pair: bool,
) -> Value {
    let batch = prompts.len();
    let length = prompts[0].len();
    assert!(count > 0 && length > 0 && prompts.iter().all(|p| p.len() == length));
    let start = Instant::now();
    let pages = (length + count).div_ceil(16);
    let cache = Cache::new(device, &model.limits().cache, batch * pages).unwrap();
    let mut generated = vec![Vec::with_capacity(count); batch];
    let mut times = vec![Vec::with_capacity(count); batch];
    // Disjoint blocks, including the first page of every request. No prefix reuse.
    let blocks: Vec<_> = (0..batch)
        .map(|i| (i * pages..(i + 1) * pages).map(|v| v as u32).collect())
        .collect();
    // Multiple short prompts can share a prompt step. Their positions and cache
    // blocks remain independent, and each request keeps its own final token.
    // A full segmented step can serve sixteen independent 64-token
    // histories and score only the final row of each. Shorter prompts
    // use a 128-row tile and select final predictions on the host.
    let segmented = pair && chunk >= 1024 && length == 64 && batch.is_multiple_of(16);
    let pack_short = !segmented
        && pair
        && length < 128
        && 128usize.is_multiple_of(length)
        && batch.is_multiple_of(128 / length);
    let group = if segmented {
        16
    } else if pack_short {
        128 / length
    } else if pair && chunk >= 512 && length == 128 && batch.is_multiple_of(4) {
        4
    } else if pair && length == 128 && chunk >= 256 {
        2
    } else {
        1
    };
    let mut first_tokens = None;
    for first in (0..batch).step_by(group) {
        let last_request = (first + group).min(batch);
        let mut cached = 0;
        while cached < length {
            let width = if pack_short || segmented {
                length
            } else if chunk >= 1024 && cached + 1024 <= length {
                1024
            } else if chunk >= 512 && cached + 512 <= length {
                512
            } else if chunk >= 256 && cached + 256 <= length {
                256
            } else if cached + 128 <= length {
                128
            } else if cached + 16 <= length {
                16
            } else if cached + 4 <= length {
                4
            } else {
                1
            };
            let end = cached + width;
            let last = end == length;
            let paired;
            let tokens = if last_request == first + 1 {
                &prompts[first][cached..end]
            } else {
                paired = prompts[first..last_request].concat();
                &paired[..]
            };
            let output = prefill(
                device,
                model,
                &cache,
                &blocks[first..last_request],
                cached,
                tokens,
                if pack_short {
                    Keep::All
                } else if last {
                    Keep::Last
                } else {
                    Keep::None
                },
            )
            .await;
            if last {
                let rows = if pack_short {
                    tokens.len()
                } else {
                    last_request - first
                };
                let ids = read_ids(device, &output, rows).await;
                // A single call returning just the selected rows already
                // holds the entire next input on each chip in request order.
                if !pack_short && group == batch {
                    first_tokens = Some(output);
                }
                let when = start.elapsed().as_secs_f64();
                let stride = if pack_short { length } else { 1 };
                for (offset, &id) in ids.iter().skip(stride - 1).step_by(stride).enumerate() {
                    generated[first + offset].push(id);
                    times[first + offset].push(when);
                }
            }
            cached = end;
        }
    }
    if count > 1 {
        let first = match first_tokens {
            Some(ids) => ids,
            None => {
                // Multiple calls or all-row prefill require compacting
                // the first predictions into a single input once.
                let ids: Vec<_> = generated.iter().map(|seq| seq[0]).collect();
                upload(device, &ids).await
            }
        };
        let mut spans: Vec<_> = blocks
            .iter()
            .map(|pages| Span {
                pages,
                cached: length,

                len: 1,
            })
            .collect();
        let mut pending = Some(submit(device, model, &cache, &spans, &first, Keep::Last).await);
        while let Some(output) = pending.take() {
            // Each output is the only valid input for the next greedy step.
            // Submit its consumer before waiting for host delivery. The runtime
            // orders uses of both the token buffer and the cache.
            if generated[0].len() + 1 < count {
                for span in &mut spans {
                    span.cached += 1;
                }
                pending = Some(submit(device, model, &cache, &spans, &output, Keep::Last).await);
            }
            let ids = read_ids(device, &output, batch).await;
            let when = start.elapsed().as_secs_f64();
            for (i, id) in ids.into_iter().enumerate() {
                generated[i].push(id);
                times[i].push(when);
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let requests: Vec<_> = generated.into_iter().zip(times).map(|(tokens, times)| {
        json!({"tokens":tokens, "first_token_seconds":times[0], "last_token_seconds":times[count-1], "token_seconds":times})
    }).collect();
    json!({"seconds":seconds, "output_tps": (batch * count) as f64/seconds, "requests":requests})
}

fn main() {
    let mut args = env::args_os().skip(1);
    let path = args.next().expect("checkpoint directory");
    let mut cases: Vec<Value> =
        serde_json::from_slice(&fs::read(args.next().expect("workload JSON")).unwrap()).unwrap();
    let folder = PathBuf::from(
        env::var_os("OPT_RUN_DIR").expect("set OPT_RUN_DIR to a fresh output directory"),
    );
    assert!(
        !folder.join("results.json").exists()
            && !folder.join("profile.json").exists()
            && !cases.is_empty()
    );
    // An explicit profile run writes a separate trace file and cannot be mistaken for a score.
    let trace_guard = env::var_os("FURIOSA_OPT_PROFILE").map(|_| {
        use tracing_subscriber::prelude::*;
        let file = fs::File::create(folder.join("forward.json")).unwrap();
        let (layer, trace) = tracing_chrometrace::ChromeLayer::with_writer(file);
        (
            tracing::subscriber::set_default(tracing_subscriber::registry().with(layer)),
            trace,
        )
    });
    let mut device = Device::new(Topology { chips: 4, pes: 8 }).unwrap();
    let start = Instant::now();
    let checkpoint = Checkpoint::new(PathBuf::from(path), None).unwrap();
    let decoder = Decoder::open(&checkpoint, Options::new().chips(4).unwrap()).unwrap();
    let model = &decoder.to_hbm(&mut device).unwrap();
    drop(checkpoint);

    println!("Checkpoint loaded in {:.2}s", start.elapsed().as_secs_f64());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for i in 0..cases.len() {
        let prompts: Vec<Vec<i32>> =
            serde_json::from_value(cases[i]["prompt_ids"].clone()).unwrap();
        let count = cases[i]["output_tokens"].as_u64().unwrap() as usize;
        assert!(prompts.iter().flatten().all(|id| (0..153600).contains(id)));
        assert_eq!(cases[i]["batch"], prompts.len());
        assert_eq!(cases[i]["prompt"], prompts[0].len());
        let chunk = cases[i]
            .get("prompt_chunk")
            .map(|n| n.as_u64().unwrap() as usize)
            .unwrap_or_else(|| {
                env::var("EXAONE_CHUNK")
                    .map(|t| t.parse::<usize>().unwrap())
                    .unwrap_or(1024)
            });
        let pair = cases[i]
            .get("pair_prompts")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        assert!(matches!(chunk, 128 | 256 | 512 | 1024));
        cases[i]["runs"] = json!([]);
        let repetitions = if trace_guard.is_some() { 1 } else { 4 };
        for j in 0..repetitions {
            let mut run =
                runtime.block_on(generate(&mut device, model, &prompts, count, chunk, pair));
            run["warmup"] = json!(j == 0 && trace_guard.is_none());
            println!(
                "{}x{}+{count} run {j}: {} tok/s, first token {}",
                prompts.len(),
                prompts[0].len(),
                run["output_tps"],
                run["requests"][0]["tokens"][0]
            );
            cases[i]["runs"].as_array_mut().unwrap().push(run);
            fs::write(
                folder.join("results.tmp"),
                serde_json::to_vec(&cases[..=i]).unwrap(),
            )
            .unwrap();
            fs::rename(
                folder.join("results.tmp"),
                folder.join("results.partial.json"),
            )
            .unwrap();
        }
    }
    fs::rename(
        folder.join("results.partial.json"),
        folder.join(if trace_guard.is_some() {
            "profile.json"
        } else {
            "results.json"
        }),
    )
    .unwrap();
}
