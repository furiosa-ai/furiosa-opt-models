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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization"
	"sigs.k8s.io/yaml"
)

const (
	engineLabelKey      = "llm-d.ai/engine-type"
	engineType          = "furiosa-opt-serve"
	reservedTokensKey   = "opt_serve.reserved_tokens"
	queuedRequestsName  = "furiosa_opt_serve_num_requests_waiting"
	runningRequestsName = "furiosa_opt_serve_num_requests_running"
	reservedTokensName  = "furiosa_opt_serve_num_tokens_reserved"
	cacheUsageName      = "furiosa_opt_serve_kv_cache_usage_ratio"
)

type eppPlugin struct {
	Type       string          `json:"type"`
	Name       string          `json:"name"`
	Parameters json.RawMessage `json:"parameters"`
}

type endpointPickerConfig struct {
	Plugins            []eppPlugin `json:"plugins"`
	SchedulingProfiles []struct {
		Name    string `json:"name"`
		Plugins []struct {
			PluginRef string  `json:"pluginRef"`
			Weight    float64 `json:"weight"`
		} `json:"plugins"`
	} `json:"schedulingProfiles"`
}

func TestDocumentedEPPConfigScrapesAndRanksOptServeReplicas(t *testing.T) {
	config := readDocumentedConfig(t)
	metricsSource := findPlugin(t, config, "metrics-data-source")
	extractor := findPlugin(t, config, "core-metrics-extractor")
	scorerPlugin := findPlugin(t, config, "kv-cache-utilization-scorer")
	if scorerPlugin.Name != "kv-cache-util" || !profileUsesPlugin(config, scorerPlugin.Name) {
		t.Fatal("default scheduling profile must use the configured KV utilization scorer")
	}

	light := newMetricsEndpoint(t, replicaMetrics(1, 2, 3072, 0.25))
	heavy := newMetricsEndpoint(t, replicaMetrics(5, 7, 7168, 0.75))
	sourcePlugin, err := sourcemetrics.MetricsDataSourceFactory(
		metricsSource.Name,
		json.NewDecoder(bytes.NewReader(metricsSource.Parameters)),
		nil,
	)
	if err != nil {
		t.Fatalf("create configured llm-d metrics data source: %v", err)
	}
	source, ok := sourcePlugin.(fwkdl.PollingDispatcher)
	if !ok {
		t.Fatalf("metrics data source %T does not implement the public polling API", sourcePlugin)
	}

	extractorPlugin, err := extractormetrics.CoreMetricsExtractorFactory(
		extractor.Name,
		json.NewDecoder(bytes.NewReader(extractor.Parameters)),
		nil,
	)
	if err != nil {
		t.Fatalf("create configured llm-d core metrics extractor: %v", err)
	}
	if err := source.AppendExtractor(extractorPlugin); err != nil {
		t.Fatalf("attach configured core metrics extractor: %v", err)
	}

	ctx := context.Background()
	for _, endpoint := range []*fwkdl.ModelServer{light, heavy} {
		if err := source.Dispatch(ctx, endpoint); err != nil {
			t.Fatalf("scrape furiosa-opt-serve metrics for %s: %v", endpoint.GetMetadata().MetricsHost, err)
		}
	}
	assertMetrics(t, light, 1, 2, 3072)
	assertMetrics(t, heavy, 5, 7, 7168)

	scorer := kvcacheutilization.NewKVCacheUtilizationScorer().WithName(scorerPlugin.Name)
	lightScoringEndpoint := scoringEndpoint{Endpoint: light}
	heavyScoringEndpoint := scoringEndpoint{Endpoint: heavy}
	endpoints := []fwksched.Endpoint{lightScoringEndpoint, heavyScoringEndpoint}
	scores := scorer.Score(ctx, nil, endpoints)
	if len(scores) != len(endpoints) || scores[lightScoringEndpoint] <= scores[heavyScoringEndpoint] {
		t.Fatalf("expected the less-utilized furiosa-opt-serve endpoint to rank first, scores=%v", scores)
	}
	selected := endpoints[0]
	if scores[endpoints[1]] > scores[selected] {
		selected = endpoints[1]
	}
	if selected != lightScoringEndpoint {
		t.Fatalf("selected endpoint %s, want lower-cache-pressure endpoint %s", selected, light)
	}
}

type scoringEndpoint struct {
	fwkdl.Endpoint
}

func (endpoint scoringEndpoint) Get(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	return endpoint.GetAttributes().Get(key)
}

func (endpoint scoringEndpoint) Put(key fwkplugin.DataKey, value fwkdl.Cloneable) {
	endpoint.GetAttributes().Put(key, value)
}

func (endpoint scoringEndpoint) Keys() []fwkplugin.DataKey {
	return endpoint.GetAttributes().Keys()
}

func (endpoint scoringEndpoint) Clone() fwkdl.AttributeMap {
	return endpoint.GetAttributes().Clone()
}

func readDocumentedConfig(t *testing.T) endpointPickerConfig {
	t.Helper()
	path := filepath.Join("..", "..", "..", "docs", "serving", "replica-selection.md")
	doc, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read replica-selection documentation: %v", err)
	}
	if !strings.Contains(string(doc), "llm-d.ai/engine-type: furiosa-opt-serve") {
		t.Fatal("llm-d EPP documentation must label furiosa-opt-serve pods for engine metric selection")
	}
	if !strings.Contains(string(doc), "app: furiosa-opt-serve") {
		t.Fatal("llm-d EPP documentation must label furiosa-opt-serve pods for KV-event discovery")
	}
	section := strings.Index(string(doc), "## llm-d Endpoint Picker")
	if section < 0 {
		t.Fatal("llm-d EPP configuration section is missing")
	}
	content := string(doc)[section:]
	kind := strings.Index(content, "kind: EndpointPickerConfig")
	if kind < 0 {
		t.Fatal("documented llm-d EndpointPickerConfig is missing")
	}
	start := strings.LastIndex(content[:kind], "```yaml\n")
	if start < 0 {
		t.Fatal("llm-d EndpointPickerConfig YAML fence is missing")
	}
	content = content[start+len("```yaml\n"):]
	end := strings.Index(content, "\n```")
	if end < 0 {
		t.Fatal("llm-d EPP YAML configuration has no closing fence")
	}
	jsonConfig, err := yaml.YAMLToJSON([]byte(content[:end]))
	if err != nil {
		t.Fatalf("parse documented llm-d EPP config: %v", err)
	}
	var config endpointPickerConfig
	if err := json.Unmarshal(jsonConfig, &config); err != nil {
		t.Fatalf("decode documented llm-d EPP config: %v", err)
	}
	return config
}

func findPlugin(t *testing.T, config endpointPickerConfig, pluginType string) eppPlugin {
	t.Helper()
	for _, plugin := range config.Plugins {
		if plugin.Type == pluginType {
			return plugin
		}
	}
	t.Fatalf("documented EPP config has no %q plugin", pluginType)
	return eppPlugin{}
}

func profileUsesPlugin(config endpointPickerConfig, name string) bool {
	for _, profile := range config.SchedulingProfiles {
		if profile.Name != "default" {
			continue
		}
		for _, plugin := range profile.Plugins {
			if plugin.PluginRef == name && plugin.Weight > 0 {
				return true
			}
		}
	}
	return false
}

func newMetricsEndpoint(t *testing.T, exposition string) *fwkdl.ModelServer {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		_, _ = fmt.Fprint(w, exposition)
	}))
	t.Cleanup(server.Close)
	parsed, err := url.Parse(server.URL)
	if err != nil {
		t.Fatalf("parse local metrics endpoint URL: %v", err)
	}
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		MetricsHost: parsed.Host,
		Labels:      map[string]string{engineLabelKey: engineType},
	}, fwkdl.NewMetrics())
}

func replicaMetrics(queued, running, reserved uint64, cacheUsage float64) string {
	return strings.Join([]string{
		fmt.Sprintf("# TYPE %s gauge", queuedRequestsName),
		fmt.Sprintf("%s{model=\"test-model\",dp_group=\"0\"} %d", queuedRequestsName, queued),
		fmt.Sprintf("# TYPE %s gauge", runningRequestsName),
		fmt.Sprintf("%s{model=\"test-model\",dp_group=\"0\"} %d", runningRequestsName, running),
		fmt.Sprintf("# TYPE %s gauge", reservedTokensName),
		fmt.Sprintf("%s{model=\"test-model\",dp_group=\"0\"} %d", reservedTokensName, reserved),
		fmt.Sprintf("# TYPE %s gauge", cacheUsageName),
		fmt.Sprintf("%s %g", cacheUsageName, cacheUsage),
		"",
	}, "\n")
}

func assertMetrics(t *testing.T, endpoint *fwkdl.ModelServer, queued, running int, reserved uint64) {
	t.Helper()
	metrics := endpoint.GetMetrics()
	if metrics.WaitingQueueSize != queued || metrics.RunningRequestsSize != running {
		t.Fatalf("unexpected metrics: queue=%d running=%d", metrics.WaitingQueueSize, metrics.RunningRequestsSize)
	}
	tokenValue, found := attrmetrics.ReadScalarMetricValue(
		endpoint.GetAttributes(),
		attrmetrics.ScalarMetricDataKey(reservedTokensKey),
	)
	if !found || float64(tokenValue) != float64(reserved) {
		t.Fatalf("custom metric %q = %v (found=%t), want %d", reservedTokensKey, tokenValue, found, reserved)
	}
}
