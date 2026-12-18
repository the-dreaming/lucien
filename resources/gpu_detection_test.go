package resources

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestDetectGPUTelemetry(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	for _, tc := range []struct {
		backend, goos string
		count         int
		want          string
	}{
		{"MTL", "darwin", 1, "metal"},
		{"mtl", "darwin", 1, "metal"},
		{"Metal", "darwin", 1, "metal"},
		{"mEtAl", "darwin", 1, "metal"},
		{"MTL", "linux", 1, "unsupported_backend"},
		{"Metal", "darwin", 0, "no_devices"},
		{"MTL", "darwin", 2, "ambiguous_device"},
		{"Metal GPU", "darwin", 1, "unsupported_backend"},
		{"notMTL", "darwin", 1, "unsupported_backend"},
		{" Vulkan", "darwin", 1, "unsupported_backend"},
		{"CUDA", "linux", 1, "command_unavailable"},
		{"cuda", "linux", 1, "unsupported_backend"},
		{"CUDA", "linux", 0, "no_devices"},
		{"CUDA", "linux", 2, "ambiguous_device"},
	} {
		t.Run(tc.backend+"/"+tc.goos+"/"+tc.want, func(t *testing.T) {
			provider := detectGPUTelemetryForOS(tc.backend, tc.count, "fake GPU", tc.goos)
			if tc.want == "metal" {
				if _, ok := provider.(metalTelemetry); !ok {
					t.Fatalf("provider = %#v, want Metal", provider)
				}
			} else if unavailable, ok := provider.(unavailableTelemetry); !ok || unavailable.reason != tc.want {
				t.Fatalf("provider = %#v, want unavailable %s", provider, tc.want)
			}
		})
	}
}

func TestMetalDetectionAndPolicy(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake probe uses a shell script")
	}
	probe := filepath.Join(t.TempDir(), "ioreg")
	if err := os.WriteFile(probe, []byte("#!/bin/sh\n[ \"$*\" = '-r -c IOAccelerator -d 1' ] || exit 1\nprintf '\"Device Utilization %%\"=35,\\n'\n"), 0700); err != nil {
		t.Fatal(err)
	}
	for _, backend := range []string{"MTL", "Metal"} {
		t.Run(backend, func(t *testing.T) {
			provider, ok := detectGPUTelemetryForOS(backend, 1, "fake GPU", "darwin").(metalTelemetry)
			if !ok {
				t.Fatal("Metal provider not detected")
			}
			if runtime.GOOS == "darwin" {
				if _, ok := NewGPUProfile(backend, 1, "fake GPU", -1).telemetry.(metalTelemetry); !ok {
					t.Fatal("public profile did not detect Metal")
				}
			}
			provider.executable = probe
			profile := &GPUProfile{backend: backend, device: "fake GPU", configuredLayers: -1, telemetry: provider}
			layers, err := profile.Layers(t.Context())
			if err != nil || layers != -1 {
				t.Fatalf("layers = %d, error = %v; want automatic offload", layers, err)
			}
			provider.executable = filepath.Join(t.TempDir(), "missing")
			profile = &GPUProfile{configuredLayers: -1, telemetry: provider}
			if layers, err := profile.Layers(t.Context()); err != nil || layers != ConservativeGPULayers {
				t.Fatalf("missing probe: layers = %d, error = %v; want conservative offload", layers, err)
			}
		})
	}
}

func TestDetectCUDAProvider(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake probe uses a shell script")
	}
	dir := t.TempDir()
	probe := filepath.Join(dir, "nvidia-smi")
	if err := os.WriteFile(probe, []byte("#!/bin/sh\nprintf 'fake GPU, 20, 2048\\n'\n"), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir)
	provider, ok := detectGPUTelemetryForOS("CUDA", 1, "fake GPU", "linux").(cudaTelemetry)
	if !ok {
		t.Fatal("CUDA provider not detected")
	}
	profile := &GPUProfile{configuredLayers: -1, telemetry: provider}
	if layers, err := profile.Layers(t.Context()); err != nil || layers != -1 {
		t.Fatalf("layers = %d, error = %v; want automatic offload", layers, err)
	}
}
