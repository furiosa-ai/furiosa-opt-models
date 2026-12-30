/*
Copyright 2026 FuriosaAI, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package cachesalt

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
)

const defaultMaxRequestBytes = 8 << 20

// Config identifies one opt-serve deployment whose canonical checkpoint
// identity is used to isolate llm-d's request-side prefix hashes.
type Config struct {
	ModelAlias         string
	CheckpointIdentity string
	Upstream           *url.URL
	MaxRequestBytes    int64
}

// NewHandler injects llm-d's cache_salt into Chat Completions requests before
// the request reaches EPP. The alias and checkpoint identity are pinned by the
// deployment; the tenant is copied from the same user field opt-serve uses.
func NewHandler(config Config) (http.Handler, error) {
	if strings.TrimSpace(config.ModelAlias) == "" {
		return nil, errors.New("model alias must not be empty")
	}
	if strings.TrimSpace(config.CheckpointIdentity) == "" {
		return nil, errors.New("checkpoint identity must not be empty")
	}
	if config.Upstream == nil || config.Upstream.Scheme == "" || config.Upstream.Host == "" {
		return nil, errors.New("upstream must be an absolute HTTP or HTTPS URL")
	}
	if config.Upstream.Scheme != "http" && config.Upstream.Scheme != "https" {
		return nil, errors.New("upstream scheme must be http or https")
	}
	if config.MaxRequestBytes <= 0 {
		config.MaxRequestBytes = defaultMaxRequestBytes
	}

	proxy := httputil.NewSingleHostReverseProxy(config.Upstream)
	proxy.ErrorHandler = func(writer http.ResponseWriter, _ *http.Request, err error) {
		http.Error(writer, fmt.Sprintf("upstream request failed: %v", err), http.StatusBadGateway)
	}

	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.Method != http.MethodPost {
			http.Error(writer, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if request.URL.Path != "/v1/chat/completions" {
			http.NotFound(writer, request)
			return
		}
		body, err := readAndInjectSalt(request.Body, request.ContentLength, config)
		if err != nil {
			http.Error(writer, err.Error(), http.StatusBadRequest)
			return
		}
		request.Body = io.NopCloser(bytes.NewReader(body))
		request.ContentLength = int64(len(body))
		request.Header.Set("Content-Length", fmt.Sprintf("%d", len(body)))
		request.Header.Del("Transfer-Encoding")
		proxy.ServeHTTP(writer, request)
	}), nil
}

func readAndInjectSalt(body io.Reader, contentLength int64, config Config) ([]byte, error) {
	limited := io.LimitReader(body, config.MaxRequestBytes+1)
	encoded, err := io.ReadAll(limited)
	if err != nil {
		return nil, fmt.Errorf("read request body: %w", err)
	}
	if int64(len(encoded)) > config.MaxRequestBytes || contentLength > config.MaxRequestBytes {
		return nil, fmt.Errorf("request body exceeds %d bytes", config.MaxRequestBytes)
	}
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(encoded, &payload); err != nil || payload == nil {
		return nil, errors.New("request body must be a JSON object")
	}
	var model string
	if err := json.Unmarshal(payload["model"], &model); err != nil || model != config.ModelAlias {
		return nil, fmt.Errorf("request model must be %q", config.ModelAlias)
	}
	tenant := "default"
	if value, present := payload["user"]; present && !bytes.Equal(bytes.TrimSpace(value), []byte("null")) {
		if err := json.Unmarshal(value, &tenant); err != nil {
			return nil, errors.New("request user must be a string or null")
		}
	}
	salt, err := json.Marshal([]string{config.CheckpointIdentity, tenant})
	if err != nil {
		return nil, fmt.Errorf("encode canonical cache salt: %w", err)
	}
	encodedSalt, err := json.Marshal(string(salt))
	if err != nil {
		return nil, fmt.Errorf("encode cache salt field: %w", err)
	}
	payload["cache_salt"] = encodedSalt
	encoded, err = json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("encode request body: %w", err)
	}
	return encoded, nil
}
