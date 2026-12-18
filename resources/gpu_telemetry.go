package resources

import (
	"context"
	"encoding/csv"
	"errors"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"
)

type telemetryResult struct {
	sample         gpuSample
	status, reason string
}
type diagnosticTelemetry interface {
	readDiagnostic(context.Context) telemetryResult
}
type cudaTelemetry struct {
	executable, inferenceDeviceName string
	useFramebufferMemory            bool
}

func (t cudaTelemetry) Read(ctx context.Context) gpuSample { return t.readDiagnostic(ctx).sample }
func (t cudaTelemetry) readDiagnostic(ctx context.Context) telemetryResult {
	output, status, reason := gpuCommand(ctx, t.executable, "--query-gpu=name,utilization.gpu,memory.free", "--format=csv,noheader,nounits")
	if status != "success" {
		return telemetryResult{unknownGPU, status, reason}
	}
	rows, err := csv.NewReader(strings.NewReader(output)).ReadAll()
	if err != nil || len(rows) == 0 {
		return telemetryResult{unknownGPU, "unknown", "parse_invalid"}
	}
	if len(rows) != 1 {
		return telemetryResult{unknownGPU, "unknown", "ambiguous_device"}
	}
	if len(rows[0]) != 3 {
		return telemetryResult{unknownGPU, "unknown", "parse_invalid"}
	}
	if !strings.EqualFold(strings.TrimSpace(rows[0][0]), strings.TrimSpace(t.inferenceDeviceName)) {
		return telemetryResult{unknownGPU, "unknown", "mismatched_device"}
	}
	if unsupportedCUDAMetric(rows[0][1]) {
		return telemetryResult{unknownGPU, "unknown", "utilization_unsupported"}
	}
	sample, valid := parseCUDARow(rows[0], t.useFramebufferMemory)
	if !valid {
		return telemetryResult{unknownGPU, "unknown", "parse_invalid"}
	}
	reason = "ok"
	if sample.freeDedicatedMiB < 0 {
		reason = "dedicated_memory_unknown"
	}
	return telemetryResult{sample, "success", reason}
}
func detectGPUTelemetry(backend string, deviceCount int, deviceName string) gpuTelemetry {
	return detectGPUTelemetryForOS(backend, deviceCount, deviceName, runtime.GOOS)
}

func detectGPUTelemetryForOS(backend string, deviceCount int, deviceName, goos string) gpuTelemetry {
	switch {
	case (strings.EqualFold(backend, "Metal") || strings.EqualFold(backend, "MTL")) && goos == "darwin" && deviceCount == 1:
		return metalTelemetry{executable: "/usr/sbin/ioreg"}
	case backend == "CUDA" && deviceCount == 1:
		executable, err := exec.LookPath("nvidia-smi")
		if err == nil {
			return cudaTelemetry{executable, deviceName, runtime.GOARCH == "amd64" || runtime.GOARCH == "386"}
		}
		return unavailableTelemetry{"command_unavailable"}
	case deviceCount == 0:
		return unavailableTelemetry{"no_devices"}
	case deviceCount != 1:
		return unavailableTelemetry{"ambiguous_device"}
	default:
		return unavailableTelemetry{"unsupported_backend"}
	}
}

type unavailableTelemetry struct{ reason string }

func (t unavailableTelemetry) Read(context.Context) gpuSample { return unknownGPU }
func (t unavailableTelemetry) readDiagnostic(context.Context) telemetryResult {
	return telemetryResult{unknownGPU, "unknown", t.reason}
}

var metalUtilization = regexp.MustCompile(`"Device Utilization %"\s*=\s*([0-9]+)[,} ]`)

type metalTelemetry struct{ executable string }

func (t metalTelemetry) Read(ctx context.Context) gpuSample { return t.readDiagnostic(ctx).sample }
func (t metalTelemetry) readDiagnostic(ctx context.Context) telemetryResult {
	output, status, reason := gpuCommand(ctx, t.executable, "-r", "-c", "IOAccelerator", "-d", "1")
	if status != "success" {
		return telemetryResult{unknownGPU, status, reason}
	}
	matches := metalUtilization.FindAllStringSubmatch(output, 2)
	if len(matches) > 1 {
		return telemetryResult{unknownGPU, "unknown", "ambiguous_device"}
	}
	sample := parseMetal(output)
	if sample.utilizationPercent < 0 {
		return telemetryResult{sample, "unknown", "parse_invalid"}
	}
	return telemetryResult{sample, "success", "dedicated_memory_unknown"}
}
func parseMetal(output string) gpuSample {
	matches := metalUtilization.FindAllStringSubmatch(output, 2)
	if len(matches) != 1 {
		return unknownGPU
	}
	return gpuSample{parsePercent(matches[0][1]), unknownMetric}
}
func parseCUDA(output, deviceName string, useFramebufferMemory bool) gpuSample {
	rows, err := csv.NewReader(strings.NewReader(output)).ReadAll()
	if err != nil || len(rows) != 1 || len(rows[0]) != 3 {
		return unknownGPU
	}
	row := rows[0]
	if !strings.EqualFold(strings.TrimSpace(row[0]), strings.TrimSpace(deviceName)) {
		return unknownGPU
	}
	sample, _ := parseCUDARow(row, useFramebufferMemory)
	return sample
}

func parseCUDARow(row []string, useFramebufferMemory bool) (gpuSample, bool) {
	utilization := parsePercent(strings.TrimSpace(row[1]))
	if utilization < 0 {
		return unknownGPU, false
	}
	memory := strings.TrimSpace(row[2])
	result := gpuSample{utilization, unknownMetric}
	if unsupportedCUDAMetric(memory) {
		return result, true
	}
	free, err := strconv.Atoi(memory)
	if err != nil || free < 0 {
		return unknownGPU, false
	}
	if useFramebufferMemory {
		result.freeDedicatedMiB = free
	}
	return result, true
}
func unsupportedCUDAMetric(value string) bool {
	value = strings.TrimSpace(value)
	return strings.EqualFold(value, "N/A") || strings.EqualFold(value, "[Not Supported]")
}

func parsePercent(text string) int {
	value, err := strconv.Atoi(text)
	if err != nil || value < 0 || value > 100 {
		return unknownMetric
	}
	return value
}
func gpuCommand(ctx context.Context, command string, args ...string) (string, string, string) {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, command, args...)
	cmd.WaitDelay = 100 * time.Millisecond
	output, err := cmd.Output()
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return "", "failure", "timeout"
		}
		if errors.Is(ctx.Err(), context.Canceled) {
			return "", "failure", "canceled"
		}
		if errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
			return "", "failure", "command_unavailable"
		}
		var pathErr *exec.Error
		if errors.As(err, &pathErr) {
			return "", "failure", "command_unavailable"
		}
		return "", "failure", "command_failure"
	}
	return string(output), "success", "ok"
}
