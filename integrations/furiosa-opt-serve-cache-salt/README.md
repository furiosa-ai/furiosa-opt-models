# opt-serve llm-d cache-salt proxy

This small standard-library HTTP proxy supplies the `cache_salt` field llm-d v1.1 reads for exact prefix matching. It pins one opt-serve model alias and its canonical `CheckpointSnapshot.identity()`, then derives the compact JSON pair `[checkpoint identity, user]` (or `[checkpoint identity, "default"]`) and sends that pair as a JSON string before forwarding Chat Completions to opt-serve.

The proxy trusts the authenticated ingress to set `user` to the tenant identity that opt-serve will use. Deploy it after authentication and before Envoy's external-processing filter. It overwrites any caller-supplied `cache_salt` and rejects requests for a different model alias. It serves one alias; deploy one instance per model revision.

Example:

```shell
go run ./cmd/cache-salt-proxy \
  --listen 0.0.0.0:8080 \
  --upstream http://envoy-gateway:8080 \
  --model-alias public-model \
  --checkpoint-identity 'hf://org/model@<pinned-commit-sha>'
```

Run `go test ./...` from this directory. The module has no third-party dependencies.
