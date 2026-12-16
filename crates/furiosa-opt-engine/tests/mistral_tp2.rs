//! The registered Mistral TP2 logits root preserves prompt ordering and greedy output.

mod common;

use furiosa_opt_engine::LoadOptions;
use furiosa_opt_engine::decoder::{Cache, Keep, Output, Request, Served};
use furiosa_opt_std::prelude::Topology;

const MISTRAL: (&str, &str) = (
    "mistralai/Mistral-7B-v0.3",
    "caa1feb0e54d415e2df31207e5f4e273e33509b1",
);

const PROMPT: [i32; 28] = [
    1, 1328, 2124, 29515, 13396, 1032, 5454, 4240, 6477, 29493, 20900, 9366, 2223, 2059, 1137,
    5140, 1040, 6477, 781, 4062, 29515, 3963, 1117, 1040, 6333, 1070, 5845, 29572,
];

const CONTINUATION: [i32; 8] = [781, 15536, 29496, 1208, 2223, 2059, 29515, 781];

async fn logits(
    device: &mut furiosa_opt_engine::Device,
    decoder: &dyn Served,
    cache: &Cache,
    requests: &[Request],
) -> Vec<f32> {
    let submission = decoder
        .forward_tracked(device, cache, requests, &[])
        .await
        .unwrap();
    submission.completion.ended().await.unwrap();
    assert_eq!(submission.output.shape.first(), Some(&1));
    submission.output.read_f32_values(device, 0).await.unwrap()
}

async fn request(
    device: &mut furiosa_opt_engine::Device,
    token_ids: &[u32],
    blocks: &[u32],
    cached: usize,
    keep: Keep,
) -> Request {
    Request::from_token_ids(device, token_ids, vec![blocks.to_vec()], cached, keep)
        .await
        .unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    assert!(!values.is_empty() && values.iter().all(|value| value.is_finite()));
    let mut best = 0;
    for at in 1..values.len() {
        if values[at] > values[best] {
            best = at;
        }
    }
    u32::try_from(best).unwrap()
}

/// TP2 batch output selection and depth waves match the pinned greedy Mistral continuation.
#[test]
fn mistral_tp2_logits_preserve_batch_rows_and_greedy_tokens() {
    let checkpoint = common::hub_checkpoint(MISTRAL.0, MISTRAL.1, &["*.json", "*.safetensors"]);
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 2, pes: 8 });
    let options = LoadOptions::new()
        .topology(2, 1)
        .unwrap()
        .output(Output::Logits);
    let model = options.load(&mut device, &checkpoint).unwrap();
    let decoder = model.decoder().unwrap();
    let limits = decoder.limits();
    assert_eq!(decoder.chips(), 2);
    assert!((1..=16_384).contains(&limits.window));
    let cache = Cache::new(&device, &limits.cache, 8).unwrap();

    futures_executor::block_on(async {
        let token = [u32::try_from(PROMPT[0]).unwrap()];
        let batch = [
            request(&mut device, &token, &[0], 0, Keep::None).await,
            request(&mut device, &token, &[1], 0, Keep::Last).await,
        ];
        let batched = logits(&mut device, &*decoder, &cache, &batch).await;
        let alone = request(&mut device, &token, &[2], 0, Keep::Last).await;
        let single = logits(&mut device, &*decoder, &cache, std::slice::from_ref(&alone)).await;
        assert_eq!(
            batched, single,
            "an unselected row overwrote the kept logits"
        );

        let prompt = PROMPT.map(|token| u32::try_from(token).unwrap());
        let prefill = request(&mut device, &prompt, &[3, 4, 5], 0, Keep::Last).await;
        let mut next = argmax(
            &logits(
                &mut device,
                &*decoder,
                &cache,
                std::slice::from_ref(&prefill),
            )
            .await,
        );
        let mut generated = Vec::with_capacity(CONTINUATION.len());
        for index in 0..CONTINUATION.len() {
            generated.push(i32::try_from(next).unwrap());
            if index + 1 == CONTINUATION.len() {
                break;
            }
            let input = [next];
            let step = request(
                &mut device,
                &input,
                &[3, 4, 5],
                prompt.len() + index,
                Keep::Last,
            )
            .await;
            next =
                argmax(&logits(&mut device, &*decoder, &cache, std::slice::from_ref(&step)).await);
        }
        assert_eq!(generated, CONTINUATION);
    });
}
