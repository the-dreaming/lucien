package resources

import (
	"context"
	"log"
	"time"
)

type gpuSample struct {
	utilizationPercent int
	freeDedicatedMiB   int
}

var unknownGPU = gpuSample{unknownMetric, unknownMetric}

const (
	busyGPUPercent                    = 85
	quietGPUPercent                   = 55
	lowDedicatedMemoryMiB             = 512
	recoveredDedicatedMemoryMiB       = 1024
	maxLayersUnderPressure      int32 = 4
	requiredQuietReadings             = 3
	minimumQuietReadingInterval       = 10 * time.Second
	ConservativeGPULayers       int32 = 8
)

type gpuTelemetry interface {
	Read(context.Context) gpuSample
}

type gpuLogContextKey struct{}
type gpuLogContext struct {
	requestID        uint64
	operation, model string
}

// WithGPUObservation associates telemetry and policy logs with an operation.
func WithGPUObservation(ctx context.Context, requestID uint64, operation, model string) context.Context {
	return context.WithValue(ctx, gpuLogContextKey{}, gpuLogContext{requestID, operation, model})
}

type GPUProfile struct {
	backend, device       string
	startupComplete       bool
	configuredLayers      int32
	telemetry             gpuTelemetry
	reducedForPressure    bool
	automaticOffloadReady bool
	quietReadings         int
	lastQuietReading      time.Time
}

func NewGPUProfile(backend string, deviceCount int, deviceName string, configuredLayers int32) *GPUProfile {
	profile := &GPUProfile{configuredLayers: configuredLayers, backend: backend, device: deviceName}
	if configuredLayers != 0 {
		profile.telemetry = detectGPUTelemetry(backend, deviceCount, deviceName)
	}
	return profile
}

func (p *GPUProfile) read(ctx context.Context) gpuSample {
	start := time.Now()
	result := telemetryResult{unknownGPU, "unknown", "no_compatible_provider"}
	if diagnostic, ok := p.telemetry.(diagnosticTelemetry); ok {
		result = diagnostic.readDiagnostic(ctx)
	} else if p.telemetry != nil {
		result.sample = p.telemetry.Read(ctx)
		result.status, result.reason = "success", "ok"
		if result.sample.utilizationPercent < 0 {
			result.status, result.reason = "unknown", "unknown_sample"
		}
	}
	obs, _ := ctx.Value(gpuLogContextKey{}).(gpuLogContext)
	log.Printf("event=gpu_telemetry request_id=%d operation=%s model=%q backend=%q device=%q source=%T utilization_pct=%d free_dedicated_mib=%d duration_ms=%d status=%s reason=%s", obs.requestID, obs.operation, obs.model, p.backend, p.device, p.telemetry, result.sample.utilizationPercent, result.sample.freeDedicatedMiB, time.Since(start).Milliseconds(), result.status, result.reason)
	return result.sample
}
func (p *GPUProfile) Layers(ctx context.Context) (int32, error) {
	if p.configuredLayers == 0 {
		return 0, ctx.Err()
	}
	beforeReduced, beforeReady, beforeQuiet := p.reducedForPressure, p.automaticOffloadReady, p.quietReadings
	sample := p.read(ctx)
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	pressureUnconfirmed := false
	if !p.reducedForPressure && sample.pressured() {
		if err := wait(ctx, time.Second); err != nil {
			return 0, err
		}
		sample = p.read(ctx)
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if sample.pressured() {
			p.reducedForPressure = true
			p.startupComplete = true
		} else {
			pressureUnconfirmed = true
		}
	}
	layers := p.layersForReading(sample, time.Now())
	reason := "configured"
	switch {
	case p.reducedForPressure && !beforeReduced:
		reason = "pressure"
	case p.reducedForPressure && sample.utilizationPercent < 0:
		reason = "recovery_unknown"
	case p.reducedForPressure:
		reason = "recovery_pending"
	case beforeReduced && !p.reducedForPressure:
		reason = "recovery_complete"
	case sample.utilizationPercent < 0:
		reason = "unknown"
	case !beforeReady && p.automaticOffloadReady && !p.startupComplete:
		reason = "startup_idle"
	case !beforeReady && p.automaticOffloadReady:
		reason = "recovery_complete"
	case pressureUnconfirmed:
		reason = "pressure_unconfirmed"
	case p.configuredLayers < 0 && !p.automaticOffloadReady && p.startupComplete:
		reason = "recovery_pending"
	case p.configuredLayers < 0 && !p.automaticOffloadReady:
		reason = "startup_not_idle"
	}
	if p.automaticOffloadReady {
		p.startupComplete = true
	}
	obs, _ := ctx.Value(gpuLogContextKey{}).(gpuLogContext)
	log.Printf("event=gpu_policy request_id=%d operation=%s model=%q configured_layers=%d selected_layers_requested=%d actual_layers=unknown reduced_before=%t reduced_after=%t auto_ready_before=%t auto_ready_after=%t quiet_before=%d quiet_after=%d reason=%s", obs.requestID, obs.operation, obs.model, p.configuredLayers, layers, beforeReduced, p.reducedForPressure, beforeReady, p.automaticOffloadReady, beforeQuiet, p.quietReadings, reason)
	return layers, nil
}

func (p *GPUProfile) layersForReading(sample gpuSample, now time.Time) int32 {
	if p.configuredLayers == 0 {
		return 0
	}
	if p.configuredLayers < 0 && !p.startupComplete && !p.reducedForPressure && sample.quiet() {
		p.automaticOffloadReady = true
		return p.configuredLayers
	}
	if p.reducedForPressure || (p.configuredLayers < 0 && !p.automaticOffloadReady) {
		if !sample.quiet() {
			p.quietReadings = 0
		} else if (p.reducedForPressure || p.startupComplete) && (p.quietReadings == 0 || now.Sub(p.lastQuietReading) >= minimumQuietReadingInterval) {
			p.quietReadings++
			p.lastQuietReading = now
			if p.quietReadings == requiredQuietReadings {
				p.reducedForPressure = false
				p.automaticOffloadReady = true
				p.quietReadings = 0
				return p.configuredLayers
			}
		}
		if p.reducedForPressure {
			if p.configuredLayers < 0 {
				return maxLayersUnderPressure
			}
			return min(maxLayersUnderPressure, p.configuredLayers/2)
		}
		return ConservativeGPULayers
	}
	if p.configuredLayers < 0 && sample.utilizationPercent < 0 {
		p.automaticOffloadReady = false
		return ConservativeGPULayers
	}
	return p.configuredLayers
}

func (s gpuSample) pressured() bool {
	return s.utilizationPercent >= busyGPUPercent || (s.freeDedicatedMiB >= 0 && s.freeDedicatedMiB < lowDedicatedMemoryMiB)
}

func (s gpuSample) quiet() bool {
	return s.utilizationPercent >= 0 && s.utilizationPercent <= quietGPUPercent && (s.freeDedicatedMiB < 0 || s.freeDedicatedMiB >= recoveredDedicatedMemoryMiB)
}
