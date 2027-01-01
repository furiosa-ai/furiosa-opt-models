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

package llmdintegration

import (
	"context"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

func TestOptServeEventHashesMatchLLMDPrefixHash(t *testing.T) {
	fixturePath := filepath.Join("..", "..", "..", "crates", "furiosa-opt-serve", "tests", "fixtures", "llmd-v1.1-vllm-event.hex")
	fixture, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read Rust event fixture: %v", err)
	}
	payload, err := hex.DecodeString(strings.TrimSpace(string(fixture)))
	if err != nil {
		t.Fatalf("decode Rust event fixture: %v", err)
	}

	const model = "model-alias"
	const salt = "tenant-a"
	tokens := []uint32{1, 2, 3, 4}
	_, parsedModel, batch, err := engineadapter.NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-a@" + model,
		Payload: payload,
	})
	if err != nil {
		t.Fatalf("decode emitted event with llm-d VLLMAdapter: %v", err)
	}
	if parsedModel != model {
		t.Fatalf("event model = %q, want %q", parsedModel, model)
	}

	inferenceRequest := &scheduling.InferenceRequest{
		TargetModel: model,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts:   []fwkrequest.PromptTokens{{TokenIDs: tokens}},
				CacheSalt: salt,
			},
		},
	}
	want := prefixhash.GetBlockHashes(context.Background(), inferenceRequest, 2, 16)
	if len(want) != 1 || len(want[0]) != 2 {
		t.Fatalf("llm-d request hashes = %v, want two blocks", want)
	}
	if len(batch.Events) != 2 {
		t.Fatalf("event count = %d, want 2", len(batch.Events))
	}
	for index, genericEvent := range batch.Events {
		stored, ok := genericEvent.(*kvevents.BlockStoredEvent)
		if !ok {
			t.Fatalf("event %d has type %T, want BlockStoredEvent", index, genericEvent)
		}
		if len(stored.BlockHashes) != 1 {
			t.Fatalf("event %d block hashes = %v, want one", index, stored.BlockHashes)
		}
		if stored.BlockSize != 2 {
			t.Fatalf("event %d block size = %d, want 2", index, stored.BlockSize)
		}
		if index == 0 && (len(stored.ExtraKeys) != 1 || len(stored.ExtraKeys[0]) != 1 || stored.ExtraKeys[0][0] != salt) {
			t.Fatalf("root event extra keys = %v, want tenant salt %q", stored.ExtraKeys, salt)
		}
		if got, expected := stored.BlockHashes[0], uint64(want[0][index]); got != expected {
			t.Fatalf("event %d hash = %d, llm-d request hash = %d", index, got, expected)
		}
		if index == 0 {
			if stored.ParentHash != 0 {
				t.Fatalf("root event parent hash = %d, want 0", stored.ParentHash)
			}
		} else if stored.ParentHash != uint64(want[0][index-1]) {
			t.Fatalf("event %d parent hash = %d, want preceding request hash %d", index, stored.ParentHash, want[0][index-1])
		}
	}
}
