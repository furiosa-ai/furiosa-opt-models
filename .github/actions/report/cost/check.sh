#!/usr/bin/env bash
set -euo pipefail

filter="$(dirname "$0")/measure.jq"
jq -nce '
    def job($name; $attempt; $start; $finish):
      {name: ("pr / " + $name), run_attempt: $attempt, conclusion: "success",
       started_at: ("2026-01-01T" + $start + "Z"), completed_at: ("2026-01-01T" + $finish + "Z")};
    [job("lint / run"; 1; "00:01:00"; "00:02:00"),
     job("build / rust"; 2; "00:11:00"; "00:12:00"),
     job("build / run"; 2; "00:12:00"; "00:13:00"),
     job("test / run"; 2; "00:15:00"; "00:16:00"),
     job("bench / run"; 2; "00:31:00"; "00:32:00")]' | jq --arg group pr --arg attempt 2 \
    --slurpfile run <(printf '%s' '{"id":1,"event":"pull_request","created_at":"2026-01-01T00:00:00Z","run_started_at":"2026-01-01T00:10:00Z"}') \
    --slurpfile counters <(printf '%s' '{"job":"rust","kernels":0,"misses":3}') \
    -f "$filter" | jq -e '.green and .temperature == "hot" and .wall_s == 960
        and .attempt_wall_s == 360 and .queue_s == 60 and .sccache_misses == 3
        and any(.workflows[]; .workflow == "bench" and .wall_s == 60)' > /dev/null
