//! A concrete diagnostic launch keeps capture kernels out of ordinary engine specializations.

use super::super::*;
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::qwen3;
use furiosa_opt_models::models::decoder::form::Affine;

type Size = qwen3::Size<"0.6B">;
type Model = launch::Model<Size, Affine>;
type Output = <Model as Root>::LogitsPlace;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Capture the same prefix as one fresh call and as a cached one-token call.
/// The JSON input supplies `checkpoint`, `output`, `tokens` and physical `blocks`.
#[test]
#[ignore = "requires an explicit cached-checkpoint diagnostic input"]
fn captures_qwen3_0_6b_layer_zero() -> io::Result<()> {
    let input = std::env::var_os("FURIOSA_OPT_QWEN3_LAYER0_INPUT")
        .ok_or_else(|| invalid("set FURIOSA_OPT_QWEN3_LAYER0_INPUT to the probe JSON path"))?;
    let input: serde_json::Value =
        serde_json::from_slice(&std::fs::read(input)?).map_err(io::Error::other)?;
    let checkpoint = input["checkpoint"]
        .as_str()
        .ok_or_else(|| invalid("probe checkpoint must be a cached checkpoint path"))?;
    let directory = std::path::PathBuf::from(
        input["output"]
            .as_str()
            .ok_or_else(|| invalid("probe output must be a directory path"))?,
    );
    let tokens: Vec<i32> =
        serde_json::from_value(input["tokens"].clone()).map_err(io::Error::other)?;
    let blocks: Vec<u32> =
        serde_json::from_value(input["blocks"].clone()).map_err(io::Error::other)?;
    if tokens.len() < 2 {
        return Err(invalid(
            "probe tokens must contain a prefix and a final token",
        ));
    }
    let cache_blocks = blocks
        .iter()
        .max()
        .map(|&block| block as usize + 1)
        .ok_or_else(|| invalid("probe blocks must not be empty"))?;
    let checkpoint =
        Checkpoint::new(checkpoint, None).map_err(|error| io::Error::other(error.to_string()))?;
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model: Model = Load::load(&mut Context::new(&mut device), &checkpoint)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let limits = Decoder::limits(&model, Tiling::Adaptive);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let cache = Cache::new(&mut device, &limits.cache, cache_blocks)?;
        let mut capture = launch::Diagnostics::<Size>::allocate(&mut device)?;
        call(
            &model,
            &mut device,
            &cache,
            &limits,
            &blocks,
            (0, &tokens),
            &mut capture,
        )
        .await?;
        write_capture(
            &mut device,
            capture,
            &directory.join("fresh"),
            &blocks,
            0,
            &tokens,
        )
        .await?;

        let cache = Cache::new(&mut device, &limits.cache, cache_blocks)?;
        let mut capture = launch::Diagnostics::<Size>::allocate(&mut device)?;
        let prefix = tokens.len() - 1;
        call(
            &model,
            &mut device,
            &cache,
            &limits,
            &blocks,
            (0, &tokens[..prefix]),
            &mut capture,
        )
        .await?;
        call(
            &model,
            &mut device,
            &cache,
            &limits,
            &blocks,
            (prefix, &tokens[prefix..]),
            &mut capture,
        )
        .await?;
        write_capture(
            &mut device,
            capture,
            &directory.join("cached"),
            &blocks,
            prefix,
            &tokens[prefix..],
        )
        .await
    })
}

async fn call(
    model: &Model,
    device: &mut Device,
    cache: &Cache,
    limits: &Limits,
    blocks: &[u32],
    (cached, tokens): (usize, &[i32]),
    capture: &mut launch::Diagnostics<Size>,
) -> io::Result<()> {
    let bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let ids = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    let requests = [Request {
        rows: vec![blocks.to_vec()],
        cached,
        tokens: Rows::new(&ids, 0..tokens.len())?,
        keep: Keep::Last,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    }];
    let batch = Batch::<<Model as Decoder>::Adapter>::new(&requests, limits, cache, &[])?;
    let mut layers = cache.lend(<Model as Decoder>::layers)?;
    let PreparedCall {
        staged, operands, ..
    } = prepare_call::<Size, _>(device, &batch, Tiling::Adaptive).await?;
    let tokens: launch::Ids<Size> = alias(&staged.tokens, ..)?;
    let mut input: launch::Input<'_, Size> = Input::new(tokens, staged.count, &operands);
    let (place, buffer) = <Output as LogitsPlace>::allocate(device, 1)?;
    let slots = (0..<Size as Geometry>::LAYERS)
        .map(|_| <launch::Layer>::default())
        .collect();
    let place = submit_and_wait(
        device,
        model,
        &mut input,
        (&mut layers, slots),
        place,
        capture,
    )?;
    let _ = place.into_logits(buffer)?;
    Ok(())
}

async fn write_capture(
    device: &mut Device,
    capture: launch::Diagnostics<Size>,
    directory: &std::path::Path,
    blocks: &[u32],
    cached: usize,
    tokens: &[i32],
) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let buffers = [
        ("rotated-query", capture.rotated_query.into_buffer()),
        ("attention-output", capture.attention_output.into_buffer()),
        ("mlp-output", capture.mlp_output.into_buffer()),
    ];
    for (name, buffer) in buffers {
        let bytes: HostBuffer = buffer
            .to_host(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        std::fs::write(directory.join(format!("{name}.bf16")), &*bytes)?;
    }
    let metadata = serde_json::json!({
        "valid_rows": tokens.len(), "cached": cached, "tokens": tokens, "blocks": blocks,
        "rotated_query_buffer_shape": [<Size as Decode>::Reach::SIZE, KvHeads::SIZE, <Size as Geometry>::Groups::SIZE, Head::SIZE],
        "attention_output_buffer_shape": [<Size as Decode>::Reach::SIZE, KvHeads::SIZE, <Size as Geometry>::Groups::SIZE, Head::SIZE],
        "mlp_output_buffer_shape": [<Size as Decode>::Capacity::SIZE, <Size as Geometry>::Hidden::SIZE],
        "dtype": "bf16", "layout": "full raw HBM buffers; only valid_rows are initialized",
        "mlp_layout": "Blocked<Hidden, Capacity>",
    });
    std::fs::write(
        directory.join("metadata.json"),
        serde_json::to_vec_pretty(&metadata).map_err(io::Error::other)?,
    )
}
