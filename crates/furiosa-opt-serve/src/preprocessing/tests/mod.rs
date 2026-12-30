//! CPU-only preprocessing fixtures against pinned Transformers tokenizers.

use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::PathBuf,
};

use crate::{
    checkpoint::CheckpointSnapshot,
    config::InputLimits,
    request::{
        ChatMessage, ContentPart, GenerateInput, Prompt, RerankPairTemplate, SamplingConfig,
    },
};
use serde::Deserialize;

use super::{IncrementalDecoder, Processor};

const GEMMA4_REPOSITORY: &str = "unsloth/gemma-4-12b-it-NVFP4";

const PROCESSOR_FIXTURES: &str = include_str!("../../../tests/serving_processor_fixtures.json");
const INVENTORY: &str = include_str!("../../../../../docs/models/inventory.json");

struct Published {
    repository: String,
    revision: String,
}

impl Published {
    fn from_owned(repository: String, revision: String) -> Self {
        Self {
            repository,
            revision,
        }
    }

    fn tokenizer_snapshot(&self) -> PathBuf {
        let directory = hub_cache()
            .join("assets/furiosa-opt-serve")
            .join(self.repository.replace('/', "--"))
            .join(&self.revision);
        fs::create_dir_all(&directory).unwrap();

        let tokenizer = directory.join("tokenizer.json");
        if !tokenizer.exists()
            && let Some(bytes) = self.get("tokenizer.json")
        {
            fs::write(&tokenizer, bytes).unwrap();
        }
        if !tokenizer.exists() {
            let sentencepiece = ["tokenizer.model", "sentencepiece.bpe.model", "spiece.model"]
                .into_iter()
                .find_map(|file| {
                    let path = directory.join(file);
                    if path.exists() {
                        Some(path)
                    } else {
                        self.get(file).map(|bytes| {
                            fs::write(&path, bytes).unwrap();
                            path
                        })
                    }
                });
            assert!(
                sentencepiece.is_some(),
                "{} has no tokenizer model",
                self.repository
            );
        }
        for file in ["tokenizer_config.json", "chat_template.jinja"] {
            let path = directory.join(file);
            if !path.exists()
                && let Some(bytes) = self.get(file)
            {
                fs::write(path, bytes).unwrap();
            }
        }
        if self.repository == GEMMA4_REPOSITORY {
            // This CPU contract exercises Gemma4 preprocessing, not decoder media execution.
            // Load its real processor geometry and model identity from the pinned revision.
            for file in ["config.json", "processor_config.json"] {
                let path = directory.join(file);
                if !path.exists() {
                    let bytes = self.get(file).unwrap_or_else(|| {
                        panic!("pinned Gemma4 checkpoint is missing required metadata {file}")
                    });
                    fs::write(path, bytes).unwrap();
                }
            }
        }
        directory
    }

    fn get(&self, file: &str) -> Option<Vec<u8>> {
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{file}",
            self.repository, self.revision
        );
        let config = ureq::Agent::config_builder()
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .build();
        let mut request = ureq::Agent::new_with_config(config).get(&url);
        if let Ok(token) = fs::read_to_string(hub_cache().join("token")) {
            request = request.header("Authorization", format!("Bearer {}", token.trim()));
        }
        match request.call() {
            Ok(mut response) => Some(
                response
                    .body_mut()
                    .with_config()
                    .limit(u64::MAX)
                    .read_to_vec()
                    .unwrap_or_else(|error| panic!("{url}: {error}")),
            ),
            Err(ureq::Error::StatusCode(404)) => None,
            Err(error) => panic!("{url}: {error}"),
        }
    }
}

fn hub_cache() -> PathBuf {
    std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join(".cache/huggingface"))
}

#[derive(Deserialize)]
struct FixtureSet {
    reference: ReferenceVersion,
    text_input: String,
    models: Vec<CheckpointFixture>,
    qwen3_rerank: RerankFixture,
}

#[derive(Deserialize)]
struct ReferenceVersion {
    version: String,
    tokenizers_version: String,
}

#[derive(Deserialize)]
struct CheckpointFixture {
    id: String,
    revision: String,
    task: String,
    expected_text_token_ids: Vec<u32>,
    chat_messages: Option<Vec<ChatMessageFixture>>,
    expected_chat_token_ids: Option<Vec<u32>>,
}

#[derive(Deserialize)]
struct ChatMessageFixture {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct RerankFixture {
    id: String,
    revision: String,
    query: String,
    document: String,
    expected_token_ids: Vec<u32>,
    template_source: String,
}

#[derive(Deserialize)]
struct Inventory {
    models: Vec<InventoryModel>,
    fixtures: Vec<InventoryFixture>,
}

#[derive(Deserialize)]
struct InventoryFixture {
    id: String,
    revision: String,
}

#[derive(Deserialize)]
struct InventoryModel {
    id: String,
    revision: String,
    task: String,
    chat: Option<bool>,
}

fn fixtures() -> FixtureSet {
    serde_json::from_str(PROCESSOR_FIXTURES).unwrap()
}

async fn snapshot(id: String, revision: String) -> CheckpointSnapshot {
    let checkpoint = tokio::task::spawn_blocking(move || {
        Published::from_owned(id, revision).tokenizer_snapshot()
    })
    .await
    .unwrap();
    CheckpointSnapshot::resolve(checkpoint, None).await.unwrap()
}

async fn processor(id: String, revision: String) -> Processor {
    let snapshot = snapshot(id, revision).await;
    tokio::task::spawn_blocking(move || Processor::load(&snapshot).unwrap())
        .await
        .unwrap()
}

fn generate(processor: &Processor, prompt: Prompt) -> Vec<u32> {
    let request = GenerateInput::new(prompt, 1, SamplingConfig::default()).unwrap();
    processor
        .prepare_prompt(&request, &InputLimits::default())
        .unwrap()
}

#[tokio::test]
async fn pinned_checkpoint_processors_match_transformers() {
    let fixtures = fixtures();
    assert_eq!(fixtures.reference.version, "4.53.3");
    assert_eq!(fixtures.reference.tokenizers_version, "0.21.4");

    let mut inventory: Inventory = serde_json::from_str(INVENTORY).unwrap();
    // NVFP4 remains a pinned tokenizer contract even though the inventory now lists it as an
    // auxiliary checkpoint. The score-head model is covered by the dedicated rerank fixture.
    let nvfp4 = inventory
        .fixtures
        .iter()
        .find(|fixture| fixture.id == "nvidia/Llama-3.1-8B-Instruct-NVFP4")
        .expect("the NVFP4 tokenizer fixture remains pinned in the inventory");
    inventory.models.push(InventoryModel {
        id: nvfp4.id.clone(),
        revision: nvfp4.revision.clone(),
        task: "text".into(),
        chat: Some(true),
    });
    let inventory_keys = inventory
        .models
        .iter()
        .map(|model| (model.id.clone(), model.revision.clone()))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        inventory_keys.len(),
        inventory.models.len(),
        "inventory keys are unique"
    );
    let inventory = inventory
        .models
        .into_iter()
        .map(|model| ((model.id.clone(), model.revision.clone()), model))
        .collect::<HashMap<_, _>>();
    let fixture_keys = fixtures
        .models
        .iter()
        .map(|fixture| (fixture.id.clone(), fixture.revision.clone()))
        .chain(std::iter::once((
            fixtures.qwen3_rerank.id.clone(),
            fixtures.qwen3_rerank.revision.clone(),
        )))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        fixture_keys.len(),
        fixtures.models.len() + 1,
        "fixture keys are unique"
    );
    assert_eq!(
        fixture_keys, inventory_keys,
        "processor fixtures cover inventory models and the pinned NVFP4 case exactly"
    );
    assert_eq!(fixtures.models.len() + 1, inventory.len());
    assert_eq!(
        inventory[&(
            fixtures.qwen3_rerank.id.clone(),
            fixtures.qwen3_rerank.revision.clone()
        )]
            .task,
        "classification"
    );

    for fixture in fixtures.models {
        let model = inventory
            .get(&(fixture.id.clone(), fixture.revision.clone()))
            .unwrap_or_else(|| {
                panic!(
                    "{}@{} is not in model inventory",
                    fixture.id, fixture.revision
                )
            });
        assert_eq!(fixture.task, model.task);
        assert_eq!(fixture.chat_messages.is_some(), model.chat.unwrap_or(false));
        assert_eq!(
            fixture.chat_messages.is_some(),
            fixture.expected_chat_token_ids.is_some()
        );

        let processor = processor(fixture.id, fixture.revision).await;
        let input_tokens = if fixture.task == "embedding" {
            processor
                .prepare_text(&fixtures.text_input, &InputLimits::default())
                .unwrap()
        } else {
            generate(&processor, Prompt::Text(fixtures.text_input.clone()))
        };
        for skip_special in [false, true] {
            let mut decoder = IncrementalDecoder::default();
            let mut text = String::new();
            for &token in &input_tokens {
                text.push_str(&decoder.push(&processor, token, skip_special).unwrap());
            }
            text.push_str(
                &decoder
                    .finish(&processor, &input_tokens, skip_special)
                    .unwrap(),
            );
            assert_eq!(
                text,
                processor
                    .decode_tokens(&input_tokens, skip_special)
                    .unwrap(),
                "incremental decode must preserve each pinned checkpoint's full text"
            );
        }
        assert_eq!(input_tokens, fixture.expected_text_token_ids);
        assert_eq!(
            processor.decode_tokens(&input_tokens, true).unwrap(),
            fixtures.text_input
        );

        if let (Some(messages), Some(expected)) =
            (fixture.chat_messages, fixture.expected_chat_token_ids)
        {
            let messages = messages
                .into_iter()
                .map(|message| ChatMessage {
                    role: message.role,
                    content: vec![ContentPart::Text(message.content)],
                })
                .collect();
            assert_eq!(generate(&processor, Prompt::Chat(messages)), expected);
        }
    }
}

#[tokio::test]
async fn qwen3_rerank_pair_matches_transformers() {
    let fixture = fixtures().qwen3_rerank;
    assert_eq!(
        fixture.template_source,
        "Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473"
    );
    let processor = processor(fixture.id, fixture.revision).await;
    let actual = processor
        .prepare_rerank_pair(
            &fixture.query,
            &fixture.document,
            RerankPairTemplate::Qwen3,
            &InputLimits::default(),
        )
        .unwrap();
    assert_eq!(actual, fixture.expected_token_ids);
}

#[tokio::test]
async fn gemma4_encoder_preserves_image_audio_and_video_frame_order() {
    use super::{Gemma4MediaProcessor, ProcessedMedia};
    use crate::{EncodeInput, EncodeItem, MediaInput, VideoFrame};
    let inventory: serde_json::Value = serde_json::from_str(INVENTORY).unwrap();
    let checkpoint = inventory["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == GEMMA4_REPOSITORY)
        .unwrap();
    let snapshot = snapshot(
        GEMMA4_REPOSITORY.to_owned(),
        checkpoint["revision"].as_str().unwrap().to_owned(),
    )
    .await;
    let encoder =
        tokio::task::spawn_blocking(move || Gemma4MediaProcessor::load(&snapshot).unwrap())
            .await
            .unwrap();
    let image = MediaInput {
        bytes: include_bytes!("../../../../../docs/assets/favicon-64.png").to_vec(),
        mime_type: "image/png".into(),
    };
    let audio = MediaInput {
        bytes: include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav")
            .to_vec(),
        mime_type: "audio/wav".into(),
    };
    let frames = [(1, 32), (2, 224)]
        .map(|(seconds, brightness)| {
            let pixels = image::RgbImage::from_pixel(64, 64, image::Rgb([brightness; 3]));
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(pixels)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            VideoFrame {
                timestamp: std::time::Duration::from_secs(seconds),
                image: MediaInput {
                    bytes: bytes.into_inner(),
                    mime_type: "image/png".into(),
                },
            }
        })
        .to_vec();
    let input = EncodeInput::new(vec![
        EncodeItem::Image { input: image },
        EncodeItem::Audio { input: audio },
        EncodeItem::Video { frames },
    ])
    .unwrap();
    let output = encoder.process(input, &InputLimits::default()).unwrap();
    assert_eq!(output.len(), 4);
    assert!(
        matches!(&output[0], ProcessedMedia::Image { timestamp: None, shape, .. } if shape[0] > 0)
    );
    assert!(matches!(&output[1], ProcessedMedia::Audio { shape, .. } if shape[0] > 0));
    for (index, seconds, brightness) in [(2, 1, 32.0), (3, 2, 224.0)] {
        let ProcessedMedia::Image {
            timestamp,
            shape,
            values,
            ..
        } = &output[index]
        else {
            panic!("video frames must produce image features");
        };
        assert_eq!(*timestamp, Some(std::time::Duration::from_secs(seconds)));
        assert!(shape[0] > 0);
        assert!(
            values
                .iter()
                .all(|value| (*value - brightness / 255.0).abs() < 1e-6),
            "frame payloads must follow their own timestamps"
        );
    }
}
