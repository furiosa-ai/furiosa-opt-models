//! Pinned tokenizer and incremental detokenizer fixtures against Transformers.

use std::{
    collections::{BTreeSet, HashMap},
    path::PathBuf,
};

use crate::{
    ProcessingInputLimits,
    checkpoint::CheckpointSnapshot,
    text::RerankPairTemplate,
    text::{ChatMessage, ContentPart, Prompt},
};
use serde::Deserialize;

use crate::text::{IncrementalDetokenizer, TextProcessor};

const PROCESSOR_FIXTURES: &str = include_str!("../../tests/serving_processor_fixtures.json");
const INVENTORY: &str = include_str!("../../../../docs/models/inventory.json");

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
            .join("hub")
            .join(format!("models--{}", self.repository.replace('/', "--")))
            .join("snapshots")
            .join(&self.revision);
        assert!(
            directory.is_dir(),
            "pinned {}@{} is missing from the Hugging Face cache; run the checkpoint setup before CPU tests",
            self.repository,
            self.revision,
        );
        assert!(
            [
                "tokenizer.json",
                "tokenizer.model",
                "sentencepiece.bpe.model",
                "spiece.model",
            ]
            .iter()
            .any(|file| directory.join(file).is_file()),
            "pinned {}@{} snapshot is incomplete; run the checkpoint setup action (or `hf download {} --revision {}`) before CPU tests",
            self.repository,
            self.revision,
            self.repository,
            self.revision,
        );
        directory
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

async fn processor(id: String, revision: String) -> TextProcessor {
    let snapshot = snapshot(id, revision).await;
    tokio::task::spawn_blocking(move || TextProcessor::load(&snapshot).unwrap())
        .await
        .unwrap()
}

fn generate(processor: &TextProcessor, prompt: Prompt) -> Vec<u32> {
    processor
        .prepare_prompt(
            &prompt,
            &Default::default(),
            &ProcessingInputLimits::default(),
            furiosa_opt_engine::InputLimits::default().max_prompt_tokens,
        )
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
                .prepare_text(
                    &fixtures.text_input,
                    &ProcessingInputLimits::default(),
                    furiosa_opt_engine::InputLimits::default().max_prompt_tokens,
                )
                .unwrap()
        } else {
            generate(&processor, Prompt::Text(fixtures.text_input.clone()))
        };
        for skip_special in [false, true] {
            let mut detokenizer = IncrementalDetokenizer::default();
            let mut text = String::new();
            for &token in &input_tokens {
                text.push_str(&detokenizer.push(&processor, token, skip_special).unwrap());
            }
            text.push_str(
                &detokenizer
                    .finish(&processor, &input_tokens, skip_special)
                    .unwrap(),
            );
            assert_eq!(
                text,
                processor
                    .detokenize_tokens(&input_tokens, skip_special)
                    .unwrap(),
                "incremental detokenization must preserve each pinned checkpoint's full text"
            );
        }
        assert_eq!(input_tokens, fixture.expected_text_token_ids);
        assert_eq!(
            processor.detokenize_tokens(&input_tokens, true).unwrap(),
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
            &ProcessingInputLimits::default(),
            furiosa_opt_engine::InputLimits::default().max_prompt_tokens,
        )
        .unwrap();
    assert_eq!(actual, fixture.expected_token_ids);
}

#[test]
fn direct_chat_prompt_rejects_a_whitespace_only_role() {
    let processor = TextProcessor::test();
    let prompt = Prompt::Chat(vec![ChatMessage {
        role: " \t".into(),
        content: Vec::new(),
    }]);
    let error = processor
        .prepare_prompt(
            &prompt,
            &Default::default(),
            &ProcessingInputLimits::default(),
            furiosa_opt_engine::InputLimits::default().max_prompt_tokens,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        furiosa_opt_engine::EngineError::InvalidRequest(_)
    ));
}
