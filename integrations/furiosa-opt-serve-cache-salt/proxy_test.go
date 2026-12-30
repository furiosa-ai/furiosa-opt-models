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
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestProxyDerivesSaltFromPinnedRevisionAndOptServeTenant(t *testing.T) {
	const revision = "hf://org/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	upstream := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != "/v1/chat/completions" {
			t.Errorf("upstream path = %q", request.URL.Path)
		}
		var payload map[string]json.RawMessage
		if err := json.NewDecoder(request.Body).Decode(&payload); err != nil {
			t.Errorf("decode forwarded body: %v", err)
		}
		var salt string
		if err := json.Unmarshal(payload["cache_salt"], &salt); err != nil {
			t.Errorf("decode injected cache_salt: %v", err)
		}
		if salt != `["`+revision+`","tenant-a"]` {
			t.Errorf("cache_salt = %q", salt)
		}
		_, _ = io.WriteString(writer, `{"ok":true}`)
	}))
	defer upstream.Close()
	upstreamURL, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatal(err)
	}
	handler, err := NewHandler(Config{
		ModelAlias:         "public-model",
		CheckpointIdentity: revision,
		Upstream:           upstreamURL,
	})
	if err != nil {
		t.Fatal(err)
	}
	proxy := httptest.NewServer(handler)
	defer proxy.Close()

	request, err := http.NewRequest(http.MethodPost, proxy.URL+"/v1/chat/completions", strings.NewReader(
		`{"model":"public-model","user":"tenant-a","messages":[{"role":"user","content":"hi"}]}`,
	))
	if err != nil {
		t.Fatal(err)
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("proxy status = %s", response.Status)
	}
}

func TestProxyUsesDefaultTenantAndRejectsWrongModel(t *testing.T) {
	config := Config{
		ModelAlias:         "model-a",
		CheckpointIdentity: "file:///models/a",
		Upstream:           &url.URL{Scheme: "http", Host: "127.0.0.1:1"},
	}
	body, err := readAndInjectSalt(strings.NewReader(`{"model":"model-a"}`), -1, config)
	if err != nil {
		t.Fatal(err)
	}
	var payload map[string]string
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatal(err)
	}
	if payload["cache_salt"] != `["file:///models/a","default"]` {
		t.Fatalf("default tenant salt = %q", payload["cache_salt"])
	}
	if _, err := readAndInjectSalt(strings.NewReader(`{"model":"model-b"}`), -1, config); err == nil {
		t.Fatal("proxy accepted a request for another model alias")
	}
}
