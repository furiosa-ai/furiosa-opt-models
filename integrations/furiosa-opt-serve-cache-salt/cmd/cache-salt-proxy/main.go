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

package main

import (
	"flag"
	"log"
	"net/http"
	"net/url"
	"time"

	"github.com/furiosa-ai/furiosa-opt-models/integrations/furiosa-opt-serve-cache-salt"
)

func main() {
	listen := flag.String("listen", "0.0.0.0:8080", "HTTP listen address")
	upstreamText := flag.String("upstream", "", "Envoy/llm-d ingress URL")
	modelAlias := flag.String("model-alias", "", "single opt-serve model alias")
	checkpointIdentity := flag.String("checkpoint-identity", "", "canonical opt-serve CheckpointSnapshot.identity()")
	flag.Parse()

	upstream, err := url.Parse(*upstreamText)
	if err != nil {
		log.Fatalf("parse upstream URL: %v", err)
	}
	handler, err := cachesalt.NewHandler(cachesalt.Config{
		ModelAlias:         *modelAlias,
		CheckpointIdentity: *checkpointIdentity,
		Upstream:           upstream,
	})
	if err != nil {
		log.Fatalf("configure cache-salt proxy: %v", err)
	}
	server := &http.Server{
		Addr:              *listen,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
	}
	log.Printf("cache-salt proxy listening on %s for model %s", *listen, *modelAlias)
	log.Fatal(server.ListenAndServe())
}
