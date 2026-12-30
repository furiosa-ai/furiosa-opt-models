# furiosa-opt-serve and llm-d EPP integration test

This CPU-only test runs the public llm-d metrics-data-source and
core-metrics-extractor plugin factories against local furiosa-opt-serve Prometheus
endpoints, then ranks the endpoints with llm-d's KV-utilization scorer. It
reads the plugin and scheduling-profile fragment from
[`docs/serving/replica-selection.md`](../../../docs/serving/replica-selection.md)
so the tested values match the documented EPP configuration.

The test-only Go module pins `github.com/llm-d/llm-d-router` v1.1.0 and
`sigs.k8s.io/yaml` v1.6.0. It does not copy llm-d source
or add dependencies to the furiosa-opt-serve runtime. CI runs it on a CPU-only
GitHub-hosted runner with Go 1.27.4.

Run with `go test -mod=readonly ./...` from this directory.
