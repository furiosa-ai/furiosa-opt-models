{% from "commands.md" import kv_cache, precision with context %}
{%- macro k(n) %}{{ (n // 1024) ~ "K" if n % 1024 == 0 else n }}{% endmacro -%}
{%- macro prompt(w) %}{% if w.prefix is defined %}{{ k(w.prefix) }}+{{ k(w.suffix) }}{% else %}{{ k(w.input) }}{% endif %} in{% endmacro -%}
{%- macro sweep(w) %}{{ prompt(w) }}{% if w.output is defined %} / {{ k(w.output) }} out{% endif %} at concurrency {{ w.widths | join(", ") }}{% endmacro -%}
{#- The `scenario` tag the bench workflow names a workload's sweep by. -#}
{%- macro scenario(w) %}{{ [w.dataset, w.input, w.prefix, w.suffix, w.output] | select("defined") | join("-") }}{% endmacro -%}
{%- set shared_prefix = inventory.tasks.text.serving.nightly | selectattr("dataset", "defined") | first -%}
{#- A level's cell: measured on the row itself, on the checkpoint whose layers it shares, or not at all. -#}
{%- macro anchor(m) %}{{ m.doc }}.md#{{ m.id | lower | replace("/", "--") | replace(".", "-") }}{% endmacro -%}
{%- macro cell(model, measured, own) -%}
{%- if not own %}—{% elif measured is sameas model %}✓{% else %}as [{{ measured.id.split("/")[1] }}]({{ anchor(measured) }}){% endif -%}
{%- endmacro -%}
{#- The run that measured a checkpoint: its own, or the summary's when it lists none. -#}
{%- macro source(run) %}[{{ run.date }}]({{ run.run }}) at [`{{ run.commit[:9] }}`](https://github.com/furiosa-ai/furiosa-opt-models/commit/{{ run.commit }}){% endmacro -%}
{%- macro origin(model) -%}
{%- for id, run in (nightly_run.measured | default({})).items() if id | lower == model %}{{ source(run) }}{% else %}{{ source(nightly_run) }}{% endfor -%}
{%- endmacro -%}
# Models

These checkpoints run on RNGD at the speed CI measures for them.
A model is listed only while it runs in CI, so a listed model runs at its measured speed, not merely runs.

## Available models

{% for dashboard in dashboards.values() %}
{%- set rows = inventory.models | selectattr("task", "in", dashboard.tasks) | list %}
{%- set tasks = rows | map(attribute="task") | unique | list %}
### {{ dashboard.title }}

{%- set ns_types = namespace(seen=[]) %}
{%- for model in rows %}{% set t = model_types["models/" ~ model.doc ~ ".md"] %}{% if t not in ns_types.seen %}{% set ns_types.seen = ns_types.seen + [t] %}{% endif %}{% endfor %}

<div class="catalog{{ " aligned" if ns_types.seen | length > 1 }}" markdown>
{%- set ns = namespace(last=none) %}
{%- for model in rows %}
{%- set model_type = model_types["models/" ~ model.doc ~ ".md"] %}
{%- if model_type != ns.last %}
{%- if ns.last is not none %}

{% endif %}
#### {{ model_type }}

| Checkpoint |{% if tasks | length > 1 %} Task |{% endif %} Weights | KV cache | Kernel and forward | Serving |
|---|{% if tasks | length > 1 %}---|{% endif %}---|---|:-:|:-:|
{%- set ns.last = model_type %}
{%- endif %}
{%- set measured = inventory.models | selectattr("id", "equalto", model.measured_as | default(model.id)) | first %}
{%- set served = measured.task != model.task or measured is sameas model %}
| [{{ model.id }}]({{ anchor(model) }}) |{% if tasks | length > 1 %} {{ model.task | capitalize }} |{% endif %} {{ precision(model, "weights") }} | {{ kv_cache(model) }} | {{ cell(model, measured, measured.forward is defined) }} | {{ cell(model, model if served else measured, inventory.tasks[model.task].serving is defined) }} |
{%- endfor %}

</div>
{% endfor %}

A cell names the checkpoint a row takes a level from when the two share layers.
The [model inventory](inventory.json) feeds these tables, the checkpoints CI downloads and the tests it measures.

{% if nightly_run -%}
## Latest nightly

As of the [nightly run]({{ nightly_run.run }}) of {{ nightly_run.date }}. A checkpoint that run did not need to measure keeps its last results, so each row links the run and the commit that measured it:
{% for w in inventory.tasks.text.serving.nightly %}
{%- set measured = nightly_run.serving | selectattr("scenario", "equalto", scenario(w)) | list %}
{%- if measured %}

| {{ prompt(w) }}, {{ k(w.output) }} out | Concurrency | TTFT (ms) | TPOT (ms) | Output tokens/s | Measured |
| --- | --- | --- | --- | --- | --- |
{% for r in measured | sort(attribute="concurrency") | sort(attribute="model") -%}
| {% for m in inventory.models if m.id | lower == r.model %}[{{ m.id }}]({{ m.doc }}.md){% endfor %} | {{ r.concurrency }} | {{ "%.0f" | format(r.ttft_ms) }} | {{ "%.1f" | format(r.tpot_ms) }} | {{ "%.0f" | format(r.output_tokens_per_s) if r.output_tokens_per_s is not none else "—" }} | {{ origin(r.model) }} |
{% endfor %}
{%- endif %}
{%- endfor %}
{%- endif %}

## How availability is kept

- <span class="scope">PR</span> runs build and test what the diff can affect. Add the `bench` label to measure the forward tests of the checkpoints it changes and a serving smoke test of {{ sweep(inventory.tasks.text.serving.pr[0]) }}.
- <span class="scope">Nightly</span> runs test the whole inventory on main and measure the checkpoints with a `nightly` cadence in the inventory, including the long text workloads.
- <span class="scope">Weekly</span> runs, the nightly ones that start on a Sunday (UTC), measure the checkpoints of both cadences. A checkpoint without a `cadence` is weekly.
- Each skips a checkpoint whose [kernel, runtime and specification are unchanged](../develop/testing.md#skipped-checkpoints), and the scheduled ones keep its last results.
- Each family's dashboard keeps the history of its checkpoints: {% for d in dashboards.values() %}[{{ d.title }}]({{ d.share }}){{ ", " if not loop.last }}{% endfor %}. A model page embeds its checkpoint's.

### Regression gate

The performance comparison fails when a measurement rises above the same measurement of its base commit, or of the latest nightly run on main when nobody measured the base commit, by more than its level's budget:

| Level | Budget | Measured by |
| --- | --- | --- |
{%- for level, budget in inventory.budgets.items() %}
| {{ level | capitalize }} | {{ budget }}% | {{ {"kernel": "Cycle counters of the device, which host scheduling does not reach", "forward": "Host wall clock around one model call"}[level] }} |
{%- endfor %}

A kernel slowdown of more than {{ inventory.budgets.kernel }}% fails the comparison even when the forward time stays within its {{ inventory.budgets.forward }}% budget.
A measurement that neither the base commit nor a nightly run recorded has nothing to compare against; the comment names what each run was compared with.
Serving measurements are recorded without a budget: each cell is one run compared with one run of the base commit, and a saturated cell's time to first token moves by about 15% between runs that leave furiosa-opt-models unchanged.
A tail percentile would take a budget of its own, such as `serving_p99`; none is set.
The pull request's comment lists each measurement over its budget.

## What is measured

Three levels cover three layers of the stack, and a regression is attributed to the lowest level that shows it:

| Level | Measures | Unit |
| --- | --- | --- |
| Kernel | NPU kernel execution, by the profile counter at {{ inventory.cycles_per_ms // 1000000 }} GHz | Device cycles, shown in milliseconds |
| Forward | Wall-clock time of one model call, the runtime between kernels included | Milliseconds |
| Serving | Requests through vLLM, by the family's metrics | Milliseconds |

- **Serving.** `vllm bench serve` sweeps each workload; a concurrency runs {{ inventory.sweep.warmup_waves }} warm-up wave and {{ inventory.sweep.waves }} measured waves of at least {{ inventory.sweep.minimum_prompts }} requests, unless its workload in the inventory sets its own. From concurrency {{ inventory.sweep.single_wave_from }} up, one wave without warm-up runs instead. Every checkpoint runs the same concurrencies; requests beyond what its server runs at once wait, and their time to first token includes the wait. Prompts are random tokens and outputs run to full length, so every run does the same work. One server measures every workload of a checkpoint, and its prefix cache is emptied between concurrencies. CI records the median, p90 and p99 and skips a workload longer than the checkpoint's context.
  - Text generation: {% for w in inventory.tasks.text.serving.nightly %}{{ sweep(w) }}{{ "; " if not loop.last }}{% endfor %}. Time to first token (TTFT), time per output token (TPOT), inter-token latency (ITL) and request latency.
  - Shared prefix, the shape of agent and tool-use turns: {{ shared_prefix.num_prefixes }} prefixes of {{ k(shared_prefix.prefix) }} tokens are shared by all requests, each adding {{ shared_prefix.suffix }} tokens of its own. No warm-up runs, so every prefix starts uncached: at concurrency 1 the median TTFT is a cache hit's and the slowest ones are the misses'. A checkpoint served without prefix caching computes every prompt in full.
  - Embedding: {{ sweep(inventory.tasks.embedding.serving.nightly[0]) }}, one input a request. Request latency.
- **Tails.** TTFT, TPOT and request latency have one sample a request, so below 100 requests their p99 is close to the slowest request. ITL has one sample a token.
- **Phase.** A text checkpoint's forward test times the prompt's last chunk and the decode step halfway through the output, at one request and at each concurrency of the workload whose rows fit one launch and whose history fits the device's memory.
- **Shared layers.** A checkpoint sharing another's layers takes that checkpoint's kernel and forward measurements, and within its task its serving ones too.

[Measurement implementation](../develop/testing.md#measurement-implementation) describes how each level is recorded, and [Reproduce a benchmark](../develop/testing.md#reproduce-a-benchmark) how to run one.

### Reading the dashboards

| Family | Serving | Phase |
| --- | --- | --- |
| Text generation | Throughput against interactivity; TTFT, TPOT and ITL, and the p99 of each | Prefill and decode calls, by total time and device time |
| Embedding & reranking | Throughput against request latency; request latency and its p99 | — |

- **Trend charts** plot each measurement as its change from the commit measured before it, so one commit's effect reads the same at every scale. A level's budget is a dashed line. Hover a point for both values in milliseconds and the CI run; select it to open the commit. A commit on main shows its pull request's measurement of the same tree, so a pull request merged while behind main leaves no point; the nightly run adds points of main itself.
- **Throughput charts** draw the latest four nightly commits, the newest in color, each a curve over the nightly concurrencies. Throughput is concurrency × 1000 / the median TPOT or request latency, a decode or request rate of the chip; for text it leaves out prompt processing. Interactivity is 1000 / median TPOT, the token rate one request sees. A point that moves down at the same concurrency is slower; a curve that flattens shows throughput stopped growing, not where the bottleneck is.
- **Legends** highlight a series when selected. A chart without data says it has no measurement yet.
