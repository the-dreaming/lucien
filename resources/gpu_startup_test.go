package resources

import (
	"bytes"
	"log"
	"strings"
	"testing"
)

func TestUnknownThenIdlePromotesWithoutRecoveryDelay(t *testing.T) {
	p := &GPUProfile{configuredLayers: -1, telemetry: &queuedGPUTelemetry{readings: []gpuSample{unknownGPU, {35, -1}, {35, -1}}}}
	for _, want := range []int32{8, -1, -1} {
		got, err := p.Layers(t.Context())
		if err != nil || got != want {
			t.Fatalf("got %d, %v; want %d", got, err, want)
		}
	}
}

func TestRecoveryUnknownReason(t *testing.T) {
	var out bytes.Buffer
	old := log.Writer()
	log.SetOutput(&out)
	defer log.SetOutput(old)
	p := &GPUProfile{configuredLayers: -1, reducedForPressure: true, startupComplete: true, quietReadings: 1, telemetry: &queuedGPUTelemetry{readings: []gpuSample{unknownGPU}}}
	got, err := p.Layers(t.Context())
	if err != nil || got != 4 || p.quietReadings != 0 || !strings.Contains(out.String(), "reason=recovery_unknown") {
		t.Fatalf("layers=%d error=%v quiet=%d logs=%s", got, err, p.quietReadings, out.String())
	}
}

func TestInitialPolicySamples(t *testing.T) {
	for _, tc := range []struct {
		name             string
		samples          []gpuSample
		configured, want int32
		reason           string
	}{
		{"idle", []gpuSample{{40, 1024}}, -1, -1, "startup_idle"},
		{"intermediate", []gpuSample{{60, -1}}, -1, 8, "startup_not_idle"},
		{"unknown", []gpuSample{unknownGPU}, -1, 8, "unknown"},
		{"pressure", []gpuSample{{90, -1}, {90, -1}}, -1, 4, "pressure"},
		{"unconfirmed pressure", []gpuSample{{90, -1}, {60, -1}}, -1, 8, "pressure_unconfirmed"},
		{"explicit", []gpuSample{{40, -1}}, 12, 12, "configured"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			old := log.Writer()
			log.SetOutput(&out)
			defer log.SetOutput(old)
			p := &GPUProfile{configuredLayers: tc.configured, telemetry: &queuedGPUTelemetry{readings: tc.samples}}
			got, err := p.Layers(WithGPUObservation(t.Context(), 0, "load", "example"))
			if err != nil || got != tc.want {
				t.Fatalf("%d %v", got, err)
			}
			if !strings.Contains(out.String(), "reason="+tc.reason) {
				t.Fatal(out.String())
			}
			if tc.name == "pressure" && strings.Count(out.String(), "event=gpu_telemetry") != 2 {
				t.Fatal(out.String())
			}
		})
	}
}
