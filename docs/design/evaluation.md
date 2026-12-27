# Evaluation principles

Every served checkpoint is tracked on five axes, from the kernel up to the serving framework.
For the CI stages that run them, see [CI principles](ci.md); for the commands, see [Evaluate a model](../develop/testing.md#evaluate-a-model).

| Axis | Question | Compared with | Unit |
| --- | --- | --- | --- |
| 1. Fidelity | Does the chip compute the model's function? | The upstream implementation in FP32 | Top-1 agreement, KL divergence, ΔNLL |
| 2. Accuracy | Does the served model still solve the tasks? | Its own nightly history | Task score with its standard error |
| 3. Performance | How fast, at which load? | The base commit, then the latest nightly run | Cycles, call time, TTFT, TPOT, request latency, throughput, goodput |
| 4. Efficiency | At what energy? | Its own nightly history | Board watts, joules per token and per request |
| 5. Stability | Is a change a step or noise? | The measurement's own history | Shifts with their significance |

A regression is attributed to the lowest layer that shows it: fidelity before accuracy, a kernel before a call, a call before a served request.
[Measurements do not gate](ci.md#1-guarantee) a merge on any axis.

## 1. Fidelity

Fidelity compares distributions, not samples, so it shows a numerical change long before a benchmark score moves.

- **Teacher-forced, on a fixed corpus.**
  Each text checkpoint reads {{ inventory.fidelity.windows }} windows of {{ inventory.fidelity.length }} tokens of a pinned WikiText-2 file, as `fidelity` in the [model inventory](../models/inventory.json) names them.
  Every position is predicted from the corpus's own prefix, so one early disagreement cannot move every later row, as it would in free generation.
- **Against the upstream model, beside the chip.**
  The host runs Transformers in FP32 on the same windows in the same job, so the reference always has the checkpoint's revision and nothing is recorded or downloaded.
  A quantized checkpoint compares with its own quantized operations in plain Torch.
- **Top-1 agreement covers the chip's whole decoder.**
  It is the share of positions where the chip's greedy token, from its own LM head and argmax, is the reference's.
- **The divergence needs hidden rows.**
  The chip returns tokens, not vocabulary scores, so the engine's base model returns each position's final hidden row and the host applies the checkpoint's LM head in FP32.
  That gives the exact KL(P‖Q) over the vocabulary, its mean and 99th percentile, and the change of the corpus's mean negative log-likelihood (ΔNLL, the `log` of the perplexity ratio), which quantization studies report too.
  Only the Qwen3 family has a base model in the engine; the other families record top-1 agreement alone.
- **Limits.**
  `fidelity.limits` bounds each value, and a row's own `limits` replace them: rounding to FP8 flips more near-ties than BF16 does.
  A checkpoint beyond one shows as a failed job, and its values are recorded either way.

## 2. Accuracy

Accuracy runs a standard harness against the served OpenAI-compatible endpoint, so it covers tokenization, scheduling and the engine together.

- **One harness for both frameworks.**
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) sends vLLM and SGLang the same requests, so a difference between their scores is the frameworks'.
- **Greedy, pinned, complete.**
  Decoding is greedy, the harness version is pinned, and a run covers a task's whole test split; a limited run is refused.
- **Generated answers only.**
  Neither plugin returns log-probabilities yet, so tasks that score a given answer by its likelihood cannot run.
- **Scores carry their error.**
  A score is a mean over questions, so a difference within twice the combined standard error of two scores is no evidence of a change.

## 3. Performance

Kernel, forward and serving measurements cover the stack ([What is measured](../models/index.md#what-is-measured)).

- **Every framework, same client.**
  `vllm bench serve` drives both servers with the same random prompts, lengths and concurrencies; the `framework` tag separates them.
- **Latency at load, not only at one request.**
  A sweep records medians and 99th percentiles at each concurrency.
  Goodput, the rate of requests that met every latency objective of their task (`slo` in the inventory), sums up a run in one number.
  Text uses the time to first token of {{ inventory.tasks.text.slo.ttft }} ms and the time per output token of {{ inventory.tasks.text.slo.tpot }} ms.
- **Diffusion is measured by the image.**
  An image client drives `/v1/images/generations`, which vLLM-Omni and SGLang Diffusion both serve, and leaves the rows a text sweep leaves, so latency, throughput, goodput and energy follow from the same code.
  CI does not run it yet, since the inventory serves no image checkpoint.

## 4. Efficiency

Energy is measured in the same window as performance, on the chips that do the work.

- **Board power.**
  Each RNGD board reports its total power (`power1_average`, `RMS_TOTAL`) through hwmon, and a sampler reads it every 100 ms while the sweep runs.
  This is the accelerator's power, not the host's, its fans' or its power supply's.
- **Aligned by one clock.**
  The sampler and the client both read the host's monotonic clock, so a run's window opens at its first measured request and warm-up stays outside.
  A window with fewer than 10 samples records no energy, and neither does a pooling run, whose results hold no request start times.

## 5. Stability

A fixed threshold either flags noise or misses a slow drift.

- **Change points, not thresholds.**
  Each night the last 60 days of every series are split where their distribution changes, by E-divisive means with a permutation test, as MongoDB's and DataStax's performance teams scan theirs.
  A shift counts at p ≤ 0.01, with at least five nights on either side and a median moved by 3% or more, and is reported with the commits around it in the nightly run's summary.
- **Kernel cycles are left out.**
  They barely vary, so their budget against the base commit already finds each step.

## Cadence

| Run | Fidelity | Accuracy | Performance and efficiency | Stability |
| --- | --- | --- | --- | --- |
| Pull request (`bench` label) | Measured text checkpoints | — | The `pr` workloads, on each framework the change reaches | — |
| Nightly | Measured text checkpoints | Measured text checkpoints, on each framework | Every workload, on each framework | Every series |

A checkpoint that names another in `measured_as` takes its measurements from that one.

## Data

A measurement is one JSON line, `{metric, tags, value}`, named `furiosa_opt.<axis>.<name>`.
A job writes its lines to a `measure-records-*` artifact; [`metrics/collect`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/collect/action.yml) accepts only the metrics and tags that `metrics/series.json` lists, since a pull request's code wrote them, and `metrics/publish` sends them to Datadog.

## References

- MLPerf Inference: latency-bounded throughput, and the Llama 3.1 8B server objectives that `slo` takes.
- DistServe (Zhong et al., OSDI 2024): goodput under TTFT and TPOT objectives.
- E. Miller, *Adding Error Bars to Evals* (2024): standard errors of evaluation scores.
- D. Matteson and N. James, *A Nonparametric Approach for Multiple Change Point Analysis of Multivariate Data* (2014): E-divisive means.
- D. Daly et al., *The Use of Change Point Detection to Identify Software Performance Regressions in a Continuous Integration System* (ICPE 2020).
