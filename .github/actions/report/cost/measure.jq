def second: fromdateiso8601;
def span: (map(.completed_at | second) | max) - (map(.started_at | second) | min);
def count($records; $field):
  if ($records | length) == 0 or any($records[]; .[$field] == null)
  then null else [$records[] | .[$field]] | add end;

$run[0] as $run | ($attempt | tonumber) as $attempt
| map(select(.name | startswith($group + " / "))
    | select(.name != "\($group) / cost / run")
    | . + {workflow: (.name | split(" / ")[1])}) as $jobs
| (if $group == "pr" then ["lint", "build", "test"]
   elif $group == "release" then ["build", "publish"]
   elif $group == "main" then ["build", "report", "deploy"]
   elif $run.event == "workflow_dispatch" then ["build", "test", "bench", "report"]
   else ["build", "test", "bench", "report", "deploy"] end) as $required
| [$jobs[] | select(.name == "\($group) / \(.workflow) / run" and (.workflow | IN($required[])))] as $gates
| [$jobs[] | select(.run_attempt == $attempt and .conclusion != "skipped" and .started_at != null)] as $started
| [$started[] | select(.completed_at != null)] as $finished
| [$started[] | select(.name | test(" / build / (rust|python)$"))
   | .name | split(" / ")[-1] | . as $job
   | first($counters[] | select(.job == $job)) // {}] as $builds
| count($builds; "kernels") as $kernels | count($builds; "misses") as $misses
| ($run.created_at | second) as $created
| ($run.run_started_at | second) as $attempt_start
| all($required[]; . as $name | any($gates[]; .workflow == $name and .conclusion == "success")) as $green
| (if $green then [$gates[] | select(.conclusion == "success" and .completed_at != null)]
   else $finished | map(select(.workflow | IN($required[]))) end | map(.completed_at | second) | max) as $finish
| {
    pipeline: (if $run.event == "merge_group" then "merge_queue" else $group end),
    event: $run.event, attempt: $attempt, run: $run.id, green: $green,
    conclusion: (if $green then "success" else $run.conclusion // "incomplete" end),
    wall_s: (if $finish then ($finish - $created | if . < 0 then 0 else . end) else null end),
    attempt_wall_s: (if $finish then ($finish - $attempt_start | if . < 0 then 0 else . end) else null end),
    queue_s: (if ($started | length) > 0 then
      ($started | map(.started_at | second) | min) - (if $attempt == 1 then $created else $attempt_start end)
      | if . < 0 then 0 else . end else null end),
    kernels: $kernels, sccache_misses: $misses,
    temperature: (if any($builds[]; (.kernels // 0) > 0) then "cold"
      elif $kernels == null then "unknown" else "hot" end),
    workflows: ($finished | group_by(.workflow) | map({workflow: .[0].workflow, wall_s: span}))
  }
