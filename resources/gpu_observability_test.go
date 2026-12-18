package resources

import (
	"bytes"
	"context"
	"log"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestStartupAndRecovery(t *testing.T) {
	quiet := gpuSample{55, 1024}
	intermediate := gpuSample{56, 1024}
	now := time.Now()
	p := &GPUProfile{configuredLayers: -1}
	for _, s := range []gpuSample{unknownGPU, intermediate} {
		if got := p.layersForReading(s, now); got != 8 {
			t.Fatalf("fallback %v: %d", s, got)
		}
	}
	if got := p.layersForReading(quiet, now); got != -1 {
		t.Fatalf("startup idle: %d", got)
	}
	// Layers normally marks promotion before the next reading.
	p.startupComplete = true
	if got := p.layersForReading(unknownGPU, now); got != 8 {
		t.Fatalf("unknown: %d", got)
	}
	for _, tc := range []struct {
		elapsed time.Duration
		sample  gpuSample
		want    int32
	}{
		{0, quiet, 8}, {5 * time.Second, quiet, 8}, {10 * time.Second, unknownGPU, 8},
		{20 * time.Second, quiet, 8}, {30 * time.Second, quiet, 8}, {40 * time.Second, quiet, -1},
	} {
		if got := p.layersForReading(tc.sample, now.Add(tc.elapsed)); got != tc.want {
			t.Fatalf("%v: got %d want %d", tc.elapsed, got, tc.want)
		}
	}
}

func TestTelemetryDiagnosticAndCorrelation(t *testing.T) {
	old := log.Writer()
	var logs bytes.Buffer
	log.SetOutput(&logs)
	defer log.SetOutput(old)
	profile := NewGPUProfile("unknown", 0, "", -1)
	got, err := profile.Layers(WithGPUObservation(context.Background(), 42, "generation", "model.gguf"))
	if err != nil || got != 8 {
		t.Fatalf("%d %v", got, err)
	}
	for _, field := range []string{"event=gpu_telemetry", "request_id=42", "operation=generation", `model=\"model.gguf\"`, "reason=no_devices", "utilization_pct=-1", "free_dedicated_mib=-1", "event=gpu_policy", "reason=unknown", "actual_layers=unknown"} {
		field = strings.ReplaceAll(field, `\"`, `"`)
		if !strings.Contains(logs.String(), field) {
			t.Errorf("missing %s: %s", field, logs.String())
		}
	}
}

func TestCUDAStartupMemoryDiagnosticsAndPolicy(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "probe")
	for _, tc := range []struct {
		memory, status, reason string
		want                   int32
	}{
		{"bad", "unknown", "parse_invalid", 8},
		{"-1", "unknown", "parse_invalid", 8},
		{"N/A", "success", "dedicated_memory_unknown", -1},
		{"[Not Supported]", "success", "dedicated_memory_unknown", -1},
	} {
		t.Run(tc.memory, func(t *testing.T) {
			if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'gpu, 10, "+tc.memory+"\\n'\n"), 0700); err != nil {
				t.Fatal(err)
			}
			var logs bytes.Buffer
			old := log.Writer()
			log.SetOutput(&logs)
			defer log.SetOutput(old)
			p := &GPUProfile{configuredLayers: -1, telemetry: cudaTelemetry{script, "gpu", true}}
			got, err := p.Layers(WithGPUObservation(t.Context(), 12, "load", "model"))
			if err != nil || got != tc.want {
				t.Fatalf("layers=%d error=%v", got, err)
			}
			for _, field := range []string{"request_id=12", "status=" + tc.status, "reason=" + tc.reason, "free_dedicated_mib=-1"} {
				if !strings.Contains(logs.String(), field) {
					t.Errorf("missing %s: %s", field, logs.String())
				}
			}
		})
	}
}

func TestCUDAFramebufferIgnoredDiagnostic(t *testing.T) {
	script := filepath.Join(t.TempDir(), "probe")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'gpu, 10, 2048\\n'\n"), 0700); err != nil {
		t.Fatal(err)
	}
	result := (cudaTelemetry{script, "gpu", false}).readDiagnostic(t.Context())
	if result.status != "success" || result.reason != "dedicated_memory_unknown" || result.sample.freeDedicatedMiB != -1 {
		t.Fatalf("unexpected result: %+v", result)
	}
}

func TestCUDAUtilizationDiagnosticsAndPolicy(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct{ value, reason string }{
		{"N/A", "utilization_unsupported"},
		{"[Not Supported]", "utilization_unsupported"},
		{"bad", "parse_invalid"},
		{"101", "parse_invalid"},
	} {
		t.Run(tc.value, func(t *testing.T) {
			script := filepath.Join(dir, "probe")
			if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'gpu, "+tc.value+", 2048\\n'\n"), 0700); err != nil {
				t.Fatal(err)
			}
			var logs bytes.Buffer
			old := log.Writer()
			log.SetOutput(&logs)
			defer log.SetOutput(old)
			p := &GPUProfile{configuredLayers: -1, telemetry: cudaTelemetry{script, "gpu", true}}
			got, err := p.Layers(WithGPUObservation(t.Context(), 12, "load", "model"))
			if err != nil || got != 8 {
				t.Fatalf("layers=%d error=%v", got, err)
			}
			for _, field := range []string{"request_id=12", "status=unknown", "reason=" + tc.reason, "utilization_pct=-1", "event=gpu_policy", "reason=unknown"} {
				if !strings.Contains(logs.String(), field) {
					t.Errorf("missing %s: %s", field, logs.String())
				}
			}
		})
	}
}

func TestCUDADiagnosticFailures(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "probe")
	for _, tc := range []struct{ body, status, reason string }{
		{"exit 1", "failure", "command_failure"},
		{"printf 'other, 10, 1000\\n'", "unknown", "mismatched_device"},
		{"printf 'gpu, 10, 1000\\ngpu, 10, 1000\\n'", "unknown", "ambiguous_device"},
		{"printf 'gpu, bad, 1000\\n'", "unknown", "parse_invalid"},
		{"printf 'gpu, 10, bad\\n'", "unknown", "parse_invalid"},
		{"printf 'gpu, 10, -1\\n'", "unknown", "parse_invalid"},
		{"printf 'gpu, 10, N/A\\n'", "success", "dedicated_memory_unknown"},
		{"printf 'gpu, 10, [Not Supported]\\n'", "success", "dedicated_memory_unknown"},
		{"printf 'gpu, 10, 1000\\n'", "success", "ok"},
	} {
		if err := os.WriteFile(script, []byte("#!/bin/sh\n"+tc.body+"\n"), 0700); err != nil {
			t.Fatal(err)
		}
		result := (cudaTelemetry{script, "gpu", true}).readDiagnostic(context.Background())
		if result.status != tc.status || result.reason != tc.reason {
			t.Fatalf("%s: %+v", tc.body, result)
		}
	}
	result := (cudaTelemetry{filepath.Join(dir, "missing"), "gpu", true}).readDiagnostic(context.Background())
	if result.reason != "command_unavailable" {
		t.Fatalf("missing: %+v", result)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	result = (cudaTelemetry{script, "gpu", true}).readDiagnostic(ctx)
	if result.reason != "canceled" {
		t.Fatalf("canceled: %+v", result)
	}
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexec sleep 5\n"), 0700); err != nil {
		t.Fatal(err)
	}
	result = (cudaTelemetry{script, "gpu", true}).readDiagnostic(context.Background())
	if result.reason != "timeout" {
		t.Fatalf("timeout: %+v", result)
	}
}
