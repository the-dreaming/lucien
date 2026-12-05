package model

import (
	"bytes"
	"context"
	"log"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/the-dreaming/lucien/resources"
)

func TestLogResourceBudget(t *testing.T) {
	var output bytes.Buffer
	previous := log.Writer()
	log.SetOutput(&output)
	defer log.SetOutput(previous)
	layers := int32(4)
	budget := resources.Budget{Threads: 2, AvailableMemoryPercent: 31, SlotWait: 150 * time.Millisecond, SamplingDuration: 220 * time.Millisecond}
	logResourceBudget(42, "embedding", "model.gguf", budget, 3, &layers, true)
	for _, field := range []string{`event=adaptive_resource_budget`, `request_id=42`, `operation=embedding`, `model="model.gguf"`, `threads=2`, `threads_ceiling=3`, `threads_applied=true`, `available_memory_pct=31`, `gpu_layers_requested=4`, `slot_wait_ms=150`, `sampling_ms=220`} {
		if !strings.Contains(output.String(), field) {
			t.Fatalf("missing %q in %q", field, output.String())
		}
	}
}

func TestEmbeddingWithoutConfiguredModel(t *testing.T) {
	engine := &Llama{}
	if _, err := engine.Embed(context.Background(), []string{"test"}); err == nil || !strings.Contains(err.Error(), "embedding model is not configured") {
		t.Fatalf("Embed error = %v", err)
	}
	if _, err := engine.EmbedQuery(context.Background(), "test"); err == nil {
		t.Fatal("EmbedQuery accepted an engine without an embedding model")
	}
}

func TestTokenChunksNeverExceedBatchSize(t *testing.T) {
	chunks := tokenChunks(2897, 2048)
	expected := [][2]int{{0, 2048}, {2048, 2897}}
	if len(chunks) != len(expected) {
		t.Fatalf("got %d chunks, want %d: %#v", len(chunks), len(expected), chunks)
	}
	for index := range expected {
		if chunks[index] != expected[index] {
			t.Fatalf("chunk %d = %#v, want %#v", index, chunks[index], expected[index])
		}
	}
}

func TestVerifyFileDetectsChecksumMismatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	contents := []byte("small deterministic model fixture")
	if err := os.WriteFile(path, contents, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifiedSHA256(path, "2b5bd846a7cc2c5a04cbbe4977aabb35992530f430dc895ff6965864ffbae75a"); err != nil {
		t.Fatal(err)
	}
	if _, err := verifiedSHA256(path, strings.Repeat("0", 64)); err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("checksum mismatch error = %v", err)
	}
}
