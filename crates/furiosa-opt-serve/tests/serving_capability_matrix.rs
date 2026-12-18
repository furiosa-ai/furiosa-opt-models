//! Assemble the release capability report from canonical sources for consistency testing.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use furiosa_opt_engine::registry::ARCHITECTURES;
use furiosa_opt_serve::ModelTopology;
use furiosa_opt_serve::{ScoringTaskProfile, ServeConfig, ServeEngine, TaskKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const INVENTORY_PATH: &str = "docs/models/inventory.json";
const PROFILES_PATH: &str = "docs/models/serving-profiles.json";

#[derive(Clone, Debug, Serialize)]
struct RegistryEntry {
    id: String,
    architecture: &'static str,
    size: &'static str,
    family: &'static str,
    implementation: &'static str,
    output: Option<&'static str>,
    task: Option<&'static str>,
    decoder_layers: Option<usize>,
    stage_range: Option<LayerRange>,
    chips: usize,
    adapters: usize,
    default_topology: bool,
    topologies: Vec<ModelTopology>,
}

#[derive(Clone, Debug, Serialize)]
struct LayerRange {
    start: usize,
    end: usize,
}

#[derive(Deserialize)]
struct Inventory {
    tasks: BTreeMap<String, Value>,
    models: Vec<InventoryModel>,
    fixtures: Vec<InventoryFixture>,
}

#[derive(Deserialize)]
struct InventoryModel {
    id: String,
    architecture: String,
    task: String,
    revision: String,
    serving_fixtures: Vec<IoFixtureReference>,
    #[serde(flatten)]
    metadata: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct InventoryFixture {
    id: String,
    revision: String,
    #[serde(flatten)]
    metadata: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct ServingProfileManifest {
    schema_version: u32,
    profiles: Vec<ServingProfile>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ProfileSource {
    InventoryFixture,
    ModelConfigTemplate,
    ServingProfile,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ServingTask {
    Generate,
    MultimodalGenerate,
    Embed,
    Rerank,
    Classify,
    Encode,
    Pipeline,
}

impl ServingTask {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::MultimodalGenerate => "multimodal_generate",
            Self::Embed => "embed",
            Self::Rerank => "rerank",
            Self::Classify => "classify",
            Self::Encode => "encode",
            Self::Pipeline => "pipeline",
        }
    }

    const fn registry_task(self) -> TaskKind {
        match self {
            Self::Generate | Self::MultimodalGenerate => TaskKind::Generate,
            Self::Embed => TaskKind::Embed,
            Self::Rerank => TaskKind::Rerank,
            Self::Classify => TaskKind::Classify,
            Self::Encode => TaskKind::Encode,
            Self::Pipeline => TaskKind::Pipeline,
        }
    }

    const fn score_profile_matches(self, profile: &ScoringTaskProfile) -> bool {
        matches!(
            (self, profile),
            (Self::Rerank, ScoringTaskProfile::Rerank { .. })
                | (Self::Classify, ScoringTaskProfile::Classification { .. })
        )
    }

    fn output_matches(self, output: &str) -> bool {
        match self {
            Self::Generate | Self::MultimodalGenerate => {
                matches!(output, "tokens" | "logits")
            }
            Self::Embed | Self::Encode => matches!(output, "hidden"),
            Self::Rerank | Self::Classify => matches!(output, "scores"),
            Self::Pipeline => false,
        }
    }
}

#[derive(Deserialize)]
struct ServingProfile {
    id: String,
    source: ProfileSource,
    task: ServingTask,
    required: bool,
    #[serde(default)]
    inventory_fixture: Option<String>,
    #[serde(default)]
    checkpoint: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    task_profile: Option<ScoringTaskProfile>,
    #[serde(default)]
    io_fixtures: Vec<IoFixtureReference>,
    constraints: BTreeMap<String, Value>,
}

#[derive(Clone, Deserialize, Serialize)]
struct IoFixtureReference {
    test: String,
    input: String,
    expected_output: String,
}

/// Join registry implementations, inventory checkpoints, and explicit serving profiles.
///
/// Invalid inventory bindings fail generation. Explicit profiles remain in the artifact when
/// their required registry implementation is missing, so release gaps stay visible.
pub(crate) fn generate_serving_capability_matrix(
    inventory_json: &str,
    profiles_json: &str,
) -> Result<Value, String> {
    let inventory: Inventory = serde_json::from_str(inventory_json)
        .map_err(|error| format!("invalid model inventory: {error}"))?;
    let profiles: ServingProfileManifest = serde_json::from_str(profiles_json)
        .map_err(|error| format!("invalid serving profile manifest: {error}"))?;
    if profiles.schema_version != 1 {
        return Err(format!(
            "unsupported serving profile schema version {}",
            profiles.schema_version
        ));
    }

    let registry = registry_entries();
    let registered_architectures = ARCHITECTURES
        .iter()
        .map(|(architecture, _)| *architecture)
        .collect::<HashSet<_>>();
    let mut profile_ids = HashSet::new();
    let mut inventory_models = BTreeMap::<String, Vec<Value>>::new();
    let mut inventory_model_keys = HashSet::new();

    for model in &inventory.models {
        if !inventory_model_keys.insert((model.id.as_str(), model.task.as_str())) {
            return Err(format!(
                "inventory repeats checkpoint {:?} in task {:?}",
                model.id, model.task
            ));
        }
        validate_revision(&model.id, &model.revision)?;
        validate_io_fixtures(
            &model.id,
            &model.serving_fixtures,
            Some(&model.revision),
            true,
        )?;
        let task = inventory_task(&model.task)?;
        if !inventory.tasks.contains_key(&model.task) {
            return Err(format!(
                "inventory model {:?} references missing task profile {:?}",
                model.id, model.task
            ));
        }
        let candidates = registry
            .iter()
            .filter(|entry| {
                entry.architecture == model.architecture && profile_matches(task, None, entry)
            })
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            return Err(format!(
                "inventory model {:?} ({}) has no registered {} implementation",
                model.id,
                model.architecture,
                task.as_str()
            ));
        }
        let candidate_ids = candidates
            .iter()
            .map(|entry| entry.id.as_str())
            .collect::<Vec<_>>();
        inventory_models
            .entry(model.task.clone())
            .or_default()
            .push(json!({
                "checkpoint": model.id,
                "revision": model.revision,
                "architecture": model.architecture,
                "engine_task": task_kind_name(task.registry_task()),
                "registry_candidates": candidate_ids,
                "inventory_metadata": &model.metadata,
                "io_fixtures": model.serving_fixtures,
                "selection": "checkpoint_preflight_required",
            }));
    }

    for task in inventory.tasks.keys() {
        inventory_task(task)?;
    }

    let mut fixtures_by_checkpoint = HashMap::new();
    for fixture in &inventory.fixtures {
        validate_revision(&fixture.id, &fixture.revision)?;
        if fixtures_by_checkpoint
            .insert(fixture.id.as_str(), fixture)
            .is_some()
        {
            return Err(format!(
                "inventory repeats fixture checkpoint {:?}",
                fixture.id
            ));
        }
    }
    let mut serving_profiles = Vec::with_capacity(profiles.profiles.len());
    let mut profile_fixture_bindings = BTreeMap::<(String, String), Vec<String>>::new();
    for profile in profiles.profiles {
        if profile.id.trim().is_empty() {
            return Err("serving profile ID cannot be empty".into());
        }
        if !profile_ids.insert(profile.id.clone()) {
            return Err(format!("duplicate serving profile ID {:?}", profile.id));
        }
        let fixture_binding = validate_profile_binding(&profile, &fixtures_by_checkpoint)?;
        validate_profile_task(&profile)?;
        let checkpoint_binding = fixture_binding
            .map(|(checkpoint, revision)| (Some(checkpoint), Some(revision)))
            .unwrap_or((profile.checkpoint.as_deref(), profile.revision.as_deref()));
        validate_io_fixtures(
            &profile.id,
            &profile.io_fixtures,
            checkpoint_binding.1,
            false,
        )?;
        if let Some((checkpoint, revision)) = fixture_binding {
            profile_fixture_bindings
                .entry((checkpoint.to_owned(), revision.to_owned()))
                .or_default()
                .push(profile.id.clone());
        }
        if profile
            .output
            .as_deref()
            .is_some_and(|output| !profile.task.output_matches(output))
        {
            return Err(format!(
                "serving profile {:?} output {:?} does not match task {:?}",
                profile.id,
                profile.output,
                profile.task.as_str()
            ));
        }
        if let Some(architecture) = profile.architecture.as_deref()
            && !registered_architectures.contains(architecture)
        {
            return Err(format!(
                "serving profile {:?} references unknown registry architecture {architecture:?}",
                profile.id
            ));
        }

        let candidates = profile
            .architecture
            .as_deref()
            .map(|architecture| {
                registry
                    .iter()
                    .filter(|entry| {
                        entry.architecture == architecture
                            && profile_matches(profile.task, profile.output.as_deref(), entry)
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let selection = match (profile.architecture.as_ref(), candidates.is_empty()) {
            (None, _) => "requires_checkpoint_binding",
            (Some(_), true) => "registry_gap",
            (Some(_), false) => "checkpoint_preflight_required",
        };
        let candidate_ids = candidates
            .iter()
            .map(|entry| entry.id.as_str())
            .collect::<Vec<_>>();
        serving_profiles.push(json!({
            "id": profile.id,
            "source": profile.source,
            "checkpoint": checkpoint_binding.0,
            "revision": checkpoint_binding.1,
            "architecture": profile.architecture,
            "task": profile.task,
            "required": profile.required,
            "output": profile.output,
            "task_profile": profile.task_profile,
            "io_fixtures": profile.io_fixtures,
            "constraints": profile.constraints,
            "registry_candidates": candidate_ids,
            "selection": selection,
        }));
    }
    serving_profiles.sort_by(|left, right| left["id"].as_str().cmp(&right["id"].as_str()));

    let inventory_profiles = inventory
        .tasks
        .iter()
        .map(|(id, runner)| {
            let task = inventory_task(id)?;
            let engine_task = task.registry_task();
            let mut models = inventory_models.remove(id).unwrap_or_default();
            models.sort_by(|left, right| {
                left["checkpoint"]
                    .as_str()
                    .cmp(&right["checkpoint"].as_str())
            });
            Ok(json!({
                "id": id,
                "engine_task": task_kind_name(engine_task),
                "runner": runner,
                "models": models,
            }))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut inventory_fixtures = inventory
        .fixtures
        .iter()
        .map(|fixture| {
            let mut profiles = profile_fixture_bindings
                .remove(&(fixture.id.clone(), fixture.revision.clone()))
                .unwrap_or_default();
            profiles.sort();
            json!({
                "checkpoint": fixture.id,
                "revision": fixture.revision,
                "serving_profiles": profiles,
                "inventory_metadata": &fixture.metadata,
            })
        })
        .collect::<Vec<_>>();
    inventory_fixtures.sort_by(|left, right| {
        left["checkpoint"]
            .as_str()
            .cmp(&right["checkpoint"].as_str())
            .then_with(|| left["revision"].as_str().cmp(&right["revision"].as_str()))
    });
    let implemented_architecture_count = registry
        .iter()
        .map(|entry| entry.architecture)
        .collect::<HashSet<_>>()
        .len();
    let pipeline_groups = pipeline_groups(&registry);

    Ok(json!({
        "schema_version": 1,
        "sources": {
            "registry": "crates/furiosa-opt-engine/src/registry.rs",
            "inventory": INVENTORY_PATH,
            "serving_profiles": PROFILES_PATH,
        },
        "registry": {
            "implemented_architecture_count": implemented_architecture_count,
            "implementation_count": registry.len(),
            "implementations": registry,
            "pipeline_groups": pipeline_groups,
        },
        "inventory_profiles": inventory_profiles,
        "inventory_fixtures": inventory_fixtures,
        "serving_profiles": serving_profiles,
    }))
}

fn validate_profile_binding<'inventory>(
    profile: &ServingProfile,
    fixtures_by_checkpoint: &HashMap<&'inventory str, &'inventory InventoryFixture>,
) -> Result<Option<(&'inventory str, &'inventory str)>, String> {
    let pinned_checkpoint = match (profile.checkpoint.as_deref(), profile.revision.as_deref()) {
        (Some(checkpoint), Some(revision)) => {
            validate_revision(checkpoint, revision)?;
            Some((checkpoint, revision))
        }
        (None, None) => None,
        _ => {
            return Err(format!(
                "serving profile {:?} must declare checkpoint and revision together",
                profile.id
            ));
        }
    };
    match (
        profile.source,
        profile.inventory_fixture.as_deref(),
        pinned_checkpoint,
    ) {
        (ProfileSource::InventoryFixture, Some(checkpoint), None) => {
            let fixture = fixtures_by_checkpoint.get(checkpoint).ok_or_else(|| {
                format!(
                    "serving profile {:?} references missing inventory fixture {checkpoint:?}",
                    profile.id
                )
            })?;
            Ok(Some((fixture.id.as_str(), fixture.revision.as_str())))
        }
        (ProfileSource::ServingProfile, None, Some(_)) => Ok(None),
        (ProfileSource::ModelConfigTemplate, None, None) => Ok(None),
        (ProfileSource::InventoryFixture, Some(_), Some(_)) => Err(format!(
            "serving profile {:?} must reference its inventory fixture instead of duplicating checkpoint fields",
            profile.id
        )),
        (ProfileSource::InventoryFixture, None, _) => Err(format!(
            "serving profile {:?} must reference an inventory fixture",
            profile.id
        )),
        (ProfileSource::ServingProfile | ProfileSource::ModelConfigTemplate, Some(_), _) => {
            Err(format!(
                "serving profile {:?} cannot declare an inventory fixture reference",
                profile.id
            ))
        }
        (ProfileSource::ServingProfile, None, None) => Err(format!(
            "serving profile {:?} requires a pinned checkpoint",
            profile.id
        )),
        (ProfileSource::ModelConfigTemplate, None, Some(_)) => Err(format!(
            "model-config template {:?} must bind its checkpoint at load time",
            profile.id
        )),
    }
}

fn validate_profile_task(profile: &ServingProfile) -> Result<(), String> {
    if let Some(task_profile) = &profile.task_profile {
        task_profile
            .validate()
            .map_err(|error| format!("invalid task profile {:?}: {error}", profile.id))?;
    }
    match (&profile.task_profile, profile.task) {
        (Some(task_profile), task) if task.score_profile_matches(task_profile) => Ok(()),
        (Some(_), ServingTask::Rerank | ServingTask::Classify) => Err(format!(
            "serving profile {:?} task does not match its score task profile",
            profile.id
        )),
        (None, ServingTask::Rerank | ServingTask::Classify) => Err(format!(
            "scoring profile {:?} must declare its typed task_profile",
            profile.id
        )),
        (Some(_), _) => Err(format!(
            "non-scoring profile {:?} cannot declare a score task_profile",
            profile.id
        )),
        (None, _) => Ok(()),
    }
}

fn validate_io_fixtures(
    owner: &str,
    fixtures: &[IoFixtureReference],
    revision: Option<&str>,
    required: bool,
) -> Result<(), String> {
    if required && fixtures.is_empty() {
        return Err(format!(
            "inventory profile {owner:?} has no pinned input/output fixture"
        ));
    }
    let mut cases = HashSet::new();
    for fixture in fixtures {
        if fixture.input.trim().is_empty() || fixture.expected_output.trim().is_empty() {
            return Err(format!(
                "profile {owner:?} has a fixture without input or expected output"
            ));
        }
        let (path, case) = fixture.test.split_once("::").ok_or_else(|| {
            format!(
                "profile {owner:?} fixture {:?} must use path::test format",
                fixture.test
            )
        })?;
        let source_path = Path::new(path);
        if source_path.is_absolute()
            || source_path
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
            || !(path.starts_with("crates/furiosa-opt-engine/tests/")
                || path.starts_with("crates/furiosa-opt-serve/tests/"))
        {
            return Err(format!(
                "profile {owner:?} fixture path {path:?} must be under engine or opt-serve tests"
            ));
        }
        if case.trim().is_empty() || !cases.insert(fixture.test.as_str()) {
            return Err(format!(
                "profile {owner:?} has an empty or duplicate fixture test {:?}",
                fixture.test
            ));
        }
        let repository_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .map_err(|error| format!("cannot resolve repository root: {error}"))?;
        let source_path = repository_root.join(source_path);
        let source = fs::read_to_string(&source_path).map_err(|error| {
            format!("profile {owner:?} fixture source {path:?} cannot be read: {error}")
        })?;
        if !source.contains(case) {
            return Err(format!(
                "profile {owner:?} fixture case {case:?} is absent from {path:?}"
            ));
        }
        let fixture_sources = referenced_sources(&repository_root, &source_path, &source)?;
        if let Some(revision) = revision
            && !fixture_sources
                .iter()
                .any(|(_, source)| source.contains(revision))
        {
            return Err(format!(
                "profile {owner:?} fixture source {path:?} does not pin revision {revision}"
            ));
        }
    }
    Ok(())
}

fn referenced_sources(
    root: &Path,
    source_path: &Path,
    source: &str,
) -> Result<Vec<(PathBuf, String)>, String> {
    let repository_root = root
        .canonicalize()
        .map_err(|error| format!("cannot resolve repository root: {error}"))?;
    let mut pending = vec![(source_path.to_path_buf(), source.to_owned())];
    let mut visited = HashSet::new();
    let mut sources = Vec::new();
    while let Some((path, source)) = pending.pop() {
        let path = path
            .canonicalize()
            .map_err(|error| format!("cannot resolve fixture source {path:?}: {error}"))?;
        if !path.starts_with(&repository_root) {
            return Err(format!("fixture source {path:?} is outside the repository"));
        }
        if !visited.insert(path.clone()) {
            continue;
        }
        sources.push((path.clone(), source.clone()));

        let module_base = if matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some("mod.rs" | "lib.rs" | "main.rs")
        ) || path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "tests")
        {
            path.parent().unwrap_or(&repository_root).to_path_buf()
        } else {
            path.parent()
                .unwrap_or(&repository_root)
                .join(path.file_stem().unwrap_or_default())
        };
        for module in declared_modules(&source) {
            let candidates = [
                module_base.join(format!("{module}.rs")),
                module_base.join(module).join("mod.rs"),
            ];
            if let Some(module_path) = candidates.into_iter().find(|candidate| candidate.is_file())
            {
                let contents = fs::read_to_string(&module_path).map_err(|error| {
                    format!("fixture module {module_path:?} cannot be read: {error}")
                })?;
                pending.push((module_path, contents));
            }
        }
        for included in included_sources(&repository_root, &path, &source)? {
            let contents = fs::read_to_string(&included).map_err(|error| {
                format!("included fixture source {included:?} cannot be read: {error}")
            })?;
            pending.push((included, contents));
        }
    }
    Ok(sources)
}

fn declared_modules(source: &str) -> Vec<&str> {
    source
        .lines()
        .filter(|line| line.trim_start() == *line)
        .filter_map(|line| {
            let line = line.split_once("//").map_or(line, |(code, _)| code).trim();
            let line = ["pub(crate) ", "pub(super) ", "pub "]
                .into_iter()
                .find_map(|visibility| line.strip_prefix(visibility))
                .unwrap_or(line);
            line.strip_prefix("mod ")?.strip_suffix(';')
        })
        .map(str::trim)
        .filter(|name| {
            !name.is_empty() && name.chars().all(|c| c == '_' || c.is_ascii_alphanumeric())
        })
        .collect()
}

fn included_sources(
    repository_root: &Path,
    source_path: &Path,
    source: &str,
) -> Result<Vec<PathBuf>, String> {
    let Some(parent) = source_path.parent() else {
        return Ok(Vec::new());
    };
    let mut paths = Vec::new();
    let mut remaining = source;
    while let Some((_, after_marker)) = remaining.split_once("include_str!(") {
        let after_marker = after_marker.trim_start();
        let Some(after_quote) = after_marker.strip_prefix('"') else {
            remaining = after_marker;
            continue;
        };
        let Some((relative, after_path)) = after_quote.split_once('"') else {
            break;
        };
        let relative = Path::new(relative);
        if relative.is_absolute() {
            return Err(format!(
                "fixture source {source_path:?} includes a non-local fixture path {relative:?}"
            ));
        }
        let included = parent
            .join(relative)
            .canonicalize()
            .map_err(|error| format!("cannot resolve included fixture {relative:?}: {error}"))?;
        if !included.starts_with(repository_root) {
            return Err(format!(
                "fixture source {source_path:?} includes path {relative:?} outside the repository"
            ));
        }
        paths.push(included);
        remaining = after_path;
    }
    Ok(paths)
}

fn registry_entries() -> Vec<RegistryEntry> {
    let frontend_tasks = ServeEngine::inspect_config(&ServeConfig::default(), None)
        .expect("the empty service config reports the registry without opening devices")
        .engine_registry
        .into_iter()
        .map(|entry| (entry.architecture, entry.implementations))
        .collect::<BTreeMap<_, _>>();
    ARCHITECTURES
        .iter()
        .flat_map(|(architecture, implementations)| {
            let tasks = frontend_tasks
                .get(*architecture)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            assert_eq!(
                tasks.len(),
                implementations.len(),
                "the frontend registry preserves every implementation"
            );
            implementations
                .iter()
                .enumerate()
                .map(move |(index, implementation)| {
                    let class = implementation.class();
                    let profile = &tasks[index];
                    RegistryEntry {
                        id: format!("{architecture}#{index}"),
                        architecture: *architecture,
                        size: implementation.size(),
                        family: class.family,
                        implementation: class.name,
                        output: profile.output.as_deref().map(|output| match output {
                            "tokens" => "tokens",
                            "logits" => "logits",
                            "hidden" => "hidden",
                            "scores" => "scores",
                            _ => unreachable!("catalog output is a known decoder contract"),
                        }),
                        task: profile.task.map(task_kind_name),
                        decoder_layers: None,
                        stage_range: None,
                        chips: implementation.chips(),
                        adapters: implementation.adapters(),
                        default_topology: true,
                        topologies: profile.topologies.clone(),
                    }
                })
        })
        .collect()
}

fn pipeline_groups(registry: &[RegistryEntry]) -> Vec<Value> {
    let mut groups = Vec::new();
    for full_model in registry.iter().filter(|entry| {
        entry.stage_range.is_none()
            && entry.decoder_layers.is_some_and(|layers| layers > 0)
            && entry.task == Some("generate")
            && matches!(entry.output, Some("tokens" | "logits"))
    }) {
        let layer_count = full_model
            .decoder_layers
            .expect("the full-model filter requires decoder layers");
        for topology in full_model
            .topologies
            .iter()
            .filter(|topology| topology.pipeline_parallel() == 1)
        {
            let tensor_parallel = topology.tensor_parallel();
            let final_output = full_model
                .output
                .expect("the generation filter requires an output");
            let mut chains = Vec::new();
            collect_stage_chains(
                registry,
                full_model,
                tensor_parallel,
                layer_count,
                0,
                final_output,
                &mut Vec::new(),
                &mut chains,
            );
            for chain in chains.into_iter().filter(|chain| chain.len() > 1) {
                let pipeline_parallel = chain.len();
                let stages = chain
                    .iter()
                    .enumerate()
                    .map(|(index, stage)| {
                        let range = stage
                            .stage_range
                            .as_ref()
                            .expect("a pipeline chain contains only stage roots");
                        json!({
                            "index": index,
                            "registry_entry": stage.id,
                            "layer_range": range,
                            "output": stage.output,
                        })
                    })
                    .collect::<Vec<_>>();
                let stage_ids = chain
                    .iter()
                    .map(|stage| stage.id.as_str())
                    .collect::<Vec<_>>()
                    .join("+");
                groups.push(json!({
                    "id": format!("{}:{}:tp{}-pp{}:{}:{}", full_model.architecture, full_model.size,
                        tensor_parallel, pipeline_parallel, final_output, stage_ids),
                    "architecture": full_model.architecture,
                    "size": full_model.size,
                    "task": "generate",
                    "output": final_output,
                    "decoder_layers": layer_count,
                    "topology": {
                        "tensor_parallel": tensor_parallel,
                        "pipeline_parallel": pipeline_parallel,
                    },
                    "stages": stages,
                    "selection": "checkpoint_preflight_required",
                    "registry_entries": stage_ids,
                }));
            }
        }
    }
    groups.sort_by(|left, right| left["id"].as_str().cmp(&right["id"].as_str()));
    groups
}

fn collect_stage_chains<'a>(
    registry: &'a [RegistryEntry],
    full_model: &RegistryEntry,
    tensor_parallel: usize,
    layer_count: usize,
    next_layer: usize,
    final_output: &str,
    chain: &mut Vec<&'a RegistryEntry>,
    found: &mut Vec<Vec<&'a RegistryEntry>>,
) {
    for stage in registry {
        let Some(range) = stage.stage_range.as_ref() else {
            continue;
        };
        if range.start != next_layer
            || range.end <= range.start
            || range.end > layer_count
            || stage.architecture != full_model.architecture
            || stage.size != full_model.size
            || stage.family != full_model.family
            || stage.implementation != full_model.implementation
            || stage.adapters != full_model.adapters
            || stage.decoder_layers != Some(range.end - range.start)
            || !stage.topologies.iter().any(|topology| {
                topology.tensor_parallel() == tensor_parallel && topology.pipeline_parallel() == 1
            })
        {
            continue;
        }
        let stage_output = if range.end == layer_count {
            final_output
        } else {
            "hidden"
        };
        if stage.output != Some(stage_output) {
            continue;
        }
        chain.push(stage);
        if range.end == layer_count {
            found.push(chain.clone());
        } else {
            collect_stage_chains(
                registry,
                full_model,
                tensor_parallel,
                layer_count,
                range.end,
                final_output,
                chain,
                found,
            );
        }
        chain.pop();
    }
}

fn profile_matches(task: ServingTask, output: Option<&str>, entry: &RegistryEntry) -> bool {
    let output_matches = output.map_or(true, |required| entry.output == Some(required));
    let task_matches = match task.registry_task() {
        TaskKind::Rerank | TaskKind::Classify => entry.output == Some("scores"),
        task => entry.task == Some(task_kind_name(task)),
    };
    output_matches && task_matches
}

fn inventory_task(task: &str) -> Result<ServingTask, String> {
    match task {
        "text" => Ok(ServingTask::Generate),
        "embedding" => Ok(ServingTask::Embed),
        "reranking" => Ok(ServingTask::Rerank),
        "classification" => Ok(ServingTask::Classify),
        _ => Err(format!("inventory has unknown task profile {task:?}")),
    }
}

fn task_kind_name(task: TaskKind) -> &'static str {
    match task {
        TaskKind::Generate => "generate",
        TaskKind::Embed => "embed",
        TaskKind::Rerank => "rerank",
        TaskKind::Classify => "classify",
        TaskKind::Encode => "encode",
        TaskKind::Pipeline => "pipeline",
    }
}

fn validate_revision(checkpoint: &str, revision: &str) -> Result<(), String> {
    if checkpoint.trim().is_empty()
        || revision.len() != 40
        || !revision.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(format!(
            "checkpoint {checkpoint:?} has invalid pinned revision {revision:?}"
        ));
    }
    Ok(())
}

#[test]
fn checked_in_capability_matrix_matches_registry_and_manifests() {
    let matrix = generate_serving_capability_matrix(
        include_str!("../../../docs/models/inventory.json"),
        include_str!("../../../docs/models/serving-profiles.json"),
    )
    .expect("the model inventory and serving profile manifest match the Rust registry");
    let mut generated = serde_json::to_vec_pretty(&matrix)
        .expect("the serving capability matrix serializes as JSON");
    generated.push(b'\n');

    assert_eq!(
        generated.as_slice(),
        include_bytes!("../../../docs/models/serving-capability-matrix.json"),
        "the serving capability matrix is stale; update its source manifest or registry"
    );
}
