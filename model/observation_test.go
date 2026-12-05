package model

import (
	"bytes"
	"context"
	"errors"
	"log"
	"strings"
	"testing"
)

func TestOperationObservationLogsDurationsAndStatus(t *testing.T) {
	var output bytes.Buffer
	previous := log.Writer()
	log.SetOutput(&output)
	defer log.SetOutput(previous)

	observation := newOperationObservation("embedding", "test.gguf", 2)
	observation.startAcquisition()
	observation.finishAcquisition()
	observation.startInference()
	observation.stopInference()
	observation.finish(nil)
	for _, field := range []string{"event=local_inference_complete", "request_id=", "operation=embedding", `model="test.gguf"`, "status=ok", "batch_size=2", "duration_ms=", "acquisition_ms=", "inference_ms="} {
		if !strings.Contains(output.String(), field) {
			t.Fatalf("missing %q in %q", field, output.String())
		}
	}
	if strings.Contains(output.String(), "acquisition_ms=-1") || strings.Contains(output.String(), "inference_ms=-1") {
		t.Fatalf("completed phases marked unavailable: %q", output.String())
	}
	output.Reset()
	failed := newOperationObservation("generation", "test.gguf", 1)
	failed.finish(errors.New("failure"))
	for _, field := range []string{"status=error", "acquisition_ms=-1", "inference_ms=-1"} {
		if !strings.Contains(output.String(), field) {
			t.Fatalf("missing %q in %q", field, output.String())
		}
	}
	if failed.id == observation.id {
		t.Fatal("request IDs must be unique within the process")
	}
}

func TestUnconfiguredInferenceLogsFailure(t *testing.T) {
	var output bytes.Buffer
	previous := log.Writer()
	log.SetOutput(&output)
	defer log.SetOutput(previous)
	engine := &Llama{}
	_, _ = engine.Embed(context.Background(), []string{"private input"})
	_, _ = engine.Generate(context.Background(), "private prompt")
	count := 0
	for _, line := range strings.Split(output.String(), "\n") {
		if strings.Contains(line, "event=local_inference_complete") && strings.Contains(line, "status=error") {
			count++
		}
	}
	if count != 2 {
		t.Fatalf("unexpected logs: %q", output.String())
	}
	if strings.Contains(output.String(), "private input") || strings.Contains(output.String(), "private prompt") {
		t.Fatalf("input leaked to logs: %q", output.String())
	}
}
