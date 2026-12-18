package model

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	native "github.com/the-dreaming/lucien/internal/llamaruntime"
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

type fixedLayerPolicy int32

func (p fixedLayerPolicy) Layers(context.Context) (int32, error) { return int32(p), nil }

func TestUnchangedInitialLayersDoNotReload(t *testing.T) {
	for _, layers := range []int32{-1, 0, 8, 12} {
		engine := &Llama{} // No runtime: an attempted unload would panic.
		current := &layers
		if err := engine.adjustModelLayers(t.Context(), 1, "generation", "model", &current, new(bool), fixedLayerPolicy(layers)); err != nil {
			t.Fatal(err)
		}
	}
}

type fakeLoadRuntime struct {
	dir    string
	events *[]string
	loads  []int32
	fail   bool
}

func (r *fakeLoadRuntime) Path() string { return r.dir }
func (r *fakeLoadRuntime) LoadModel(_ context.Context, request native.LoadModelRequest) (*native.Model, error) {
	layers := int32(-1)
	if request.Layers != nil {
		layers = *request.Layers
	}
	r.loads = append(r.loads, layers)
	if r.events != nil {
		*r.events = append(*r.events, fmt.Sprintf("load:%d", layers))
	}
	if r.fail {
		return nil, errors.New("load failed")
	}
	return nil, nil
}
func (r *fakeLoadRuntime) UnloadModel(context.Context, string) (bool, error) { return true, nil }

type observedPolicy struct {
	events *[]string
	layers int32
}

func (p observedPolicy) Layers(context.Context) (int32, error) {
	*p.events = append(*p.events, "sample")
	return p.layers, nil
}

func TestInitialLoadBoundary(t *testing.T) {
	for _, kind := range []string{"generation", "embedding", "decision"} {
		for _, tc := range []struct {
			name       string
			adaptive   bool
			configured *int32
			selected   int32
			profile    bool
		}{
			{"idle", true, nil, -1, true}, {"unknown", true, nil, 8, true},
			{"pressure", true, nil, 4, true}, {"positive", true, ptrLayers(12), 12, true},
			{"cpu", true, ptrLayers(0), 0, false}, {"static", false, nil, -1, false},
		} {
			t.Run(kind+"/"+tc.name, func(t *testing.T) {
				dir := t.TempDir()
				if err := os.WriteFile(filepath.Join(dir, "model.gguf"), []byte("GGUFfixture"), 0600); err != nil {
					t.Fatal(err)
				}
				var events []string
				r := &fakeLoadRuntime{dir: dir, events: &events}
				spec := modelSpecification{name: "model.gguf", url: "https://example.com/model.gguf", gpuLayers: tc.configured, adaptive: tc.adaptive}
				spec.newProfile = func(context.Context) generationLayerPolicy {
					events = append(events, "profile")
					if !tc.profile {
						return nil
					}
					return observedPolicy{&events, tc.selected}
				}
				acquire := func(context.Context, int32) (resources.Budget, func(), error) {
					events = append(events, "acquire")
					return resources.Budget{}, func() { events = append(events, "release") }, nil
				}
				if _, err := prepareNativeModelWithAcquire(t.Context(), r, &spec, acquire); err != nil {
					t.Fatal(err)
				}
				if len(r.loads) != 1 || r.loads[0] != tc.selected {
					t.Fatalf("loads: %v", r.loads)
				}
				want := []string{fmt.Sprintf("load:%d", tc.selected)}
				if tc.adaptive {
					want = []string{"acquire", "profile"}
					if tc.profile {
						want = append(want, "sample")
					}
					want = append(want, fmt.Sprintf("load:%d", tc.selected), "release")
				}
				if fmt.Sprint(events) != fmt.Sprint(want) {
					t.Fatalf("events %v, want %v", events, want)
				}
				if tc.profile {
					pending := false
					if err := adjustModelLayers(t.Context(), r, 1, kind, spec.name, &spec.gpuLayers, &pending, fixedLayerPolicy(tc.selected)); err != nil {
						t.Fatal(err)
					}
					if len(r.loads) != 1 {
						t.Fatalf("redundant load: %v", r.loads)
					}
				}
			})
		}
	}
}
func TestSharedModelRolesAndInferenceLoadBoundary(t *testing.T) {
	var logs bytes.Buffer
	old := log.Writer()
	log.SetOutput(&logs)
	defer log.SetOutput(old)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.gguf"), []byte("GGUFfixture"), 0600); err != nil {
		t.Fatal(err)
	}
	r := &fakeLoadRuntime{dir: dir}
	engine := &Llama{embedName: "model.gguf", chatName: "model.gguf"}
	var events []string
	embedProfile := &observedPolicy{&events, -1}
	chatProfile := &observedPolicy{&events, 0}
	specs := []modelSpecification{
		{embedding: true, name: "model.gguf", url: "https://example.com/model.gguf", adaptive: true, newProfile: func(context.Context) generationLayerPolicy { return embedProfile }},
		{name: "model.gguf", url: "https://example.com/model.gguf", adaptive: true, newProfile: func(context.Context) generationLayerPolicy { return chatProfile }},
	}
	prepare := func(ctx context.Context, r modelLoadRuntime, s *modelSpecification) (string, error) {
		return prepareNativeModelWithAcquire(ctx, r, s, func(context.Context, int32) (resources.Budget, func(), error) {
			return resources.Budget{}, func() {}, nil
		})
	}
	if err := engine.loadSpecifications(t.Context(), r, specs, prepare); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"event=gpu_offload_change request_id=0 operation=load", "event=gpu_offload_unload request_id=0 operation=load", "unloaded=true", "selected_layers_requested=0 actual_layers=unknown status=success"} {
		if !strings.Contains(logs.String(), field) {
			t.Errorf("missing %q in %s", field, logs.String())
		}
	}
	if engine.embedGPUProfile != embedProfile || engine.gpuProfile != chatProfile || *engine.embedLayers != -1 || *engine.chatLayers != 0 || *engine.sharedLayers != 0 {
		t.Fatal("roles lost startup profiles or layers")
	}
	if err := engine.selectSharedLayers(t.Context(), r, 1, "generation", &engine.chatLayers, engine.gpuProfile); err != nil {
		t.Fatal(err)
	}
	if len(r.loads) != 2 {
		t.Fatalf("unexpected reload: %v", r.loads)
	}
	if err := engine.selectSharedLayers(t.Context(), r, 2, "embedding", &engine.embedLayers, engine.embedGPUProfile); err != nil {
		t.Fatal(err)
	}
	if err := engine.selectSharedLayers(t.Context(), r, 3, "generation", &engine.chatLayers, engine.gpuProfile); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(r.loads) != "[-1 0 -1 0]" {
		t.Fatalf("loads: %v", r.loads)
	}
	if *engine.embedLayers != -1 || *engine.chatLayers != 0 {
		t.Fatal("role selection overwritten")
	}
}

func TestSharedModelStaticSelectionRetriesAfterFailure(t *testing.T) {
	engine := &Llama{chatName: "same", embedName: "same", sharedLayers: ptrLayers(0)}
	r := &fakeLoadRuntime{fail: true}
	var selected *int32 // Static automatic offload.
	if err := engine.selectSharedLayers(t.Context(), r, 1, "embedding", &selected, nil); err == nil || !engine.sharedLoadPending || selected != nil {
		t.Fatalf("failed switch: err=%v pending=%v selected=%v", err, engine.sharedLoadPending, selected)
	}
	r.fail = false
	if err := engine.selectSharedLayers(t.Context(), r, 2, "embedding", &selected, nil); err != nil {
		t.Fatal(err)
	}
	if engine.sharedLoadPending || *selected != -1 || fmt.Sprint(r.loads) != "[-1 -1]" {
		t.Fatalf("retry: pending=%v selected=%v loads=%v", engine.sharedLoadPending, selected, r.loads)
	}
}

type snapshotLoadRuntime struct {
	fakeLoadRuntime
	contents [][]byte
}

func (r *snapshotLoadRuntime) LoadModel(ctx context.Context, request native.LoadModelRequest) (*native.Model, error) {
	data, err := os.ReadFile(filepath.Join(r.dir, request.Name))
	if err != nil {
		return nil, err
	}
	r.contents = append(r.contents, data)
	return r.fakeLoadRuntime.LoadModel(ctx, request)
}

func TestSharedModelChecksumVerifiedBeforeFirstLoad(t *testing.T) {
	for _, checkedRole := range []int{0, 1} {
		t.Run(fmt.Sprint(checkedRole), func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "model.gguf"), []byte("GGUFstale"), 0600); err != nil {
				t.Fatal(err)
			}
			fresh := []byte("GGUFfresh")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write(fresh) }))
			defer server.Close()
			sum := fmt.Sprintf("%x", sha256.Sum256(fresh))
			specs := []modelSpecification{
				{embedding: true, name: "model.gguf", url: server.URL + "/model.gguf"},
				{name: "model.gguf", url: server.URL + "/model.gguf"},
			}
			specs[checkedRole].sha256 = sum
			runtime := &snapshotLoadRuntime{fakeLoadRuntime: fakeLoadRuntime{dir: dir}}
			engine := &Llama{embedName: "model.gguf", chatName: "model.gguf"}
			if err := engine.loadSpecifications(t.Context(), runtime, specs, prepareNativeModel); err != nil {
				t.Fatal(err)
			}
			if len(runtime.contents) == 0 || !bytes.Equal(runtime.contents[0], fresh) || engine.embedSHA256 != sum || engine.chatSHA256 != sum {
				t.Fatalf("loaded %q, embedding checksum %s, generation checksum %s", runtime.contents, engine.embedSHA256, engine.chatSHA256)
			}
		})
	}
}

func TestSharedModelConflictingSourcesRejected(t *testing.T) {
	engine := &Llama{embedName: "model.gguf", chatName: "model.gguf"}
	specs := []modelSpecification{{url: "https://a.example/model.gguf"}, {url: "https://b.example/model.gguf"}}
	if err := engine.loadSpecifications(t.Context(), nil, specs, nil); err == nil {
		t.Fatal("accepted conflicting sources")
	}
}

func TestInitialSamplingAfterDownloadAndSlot(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte("GGUFfixture")) }))
	defer server.Close()
	dir := t.TempDir()
	var events []string
	r := &fakeLoadRuntime{dir: dir, events: &events}
	spec := modelSpecification{name: "model.gguf", url: server.URL + "/model.gguf", adaptive: true, newProfile: func(context.Context) generationLayerPolicy {
		events = append(events, "profile")
		return observedPolicy{&events, -1}
	}}
	acquire := func(context.Context, int32) (resources.Budget, func(), error) {
		if _, err := os.Stat(filepath.Join(dir, "model.gguf")); err != nil {
			t.Fatal("slot acquired before download completed:", err)
		}
		events = append(events, "acquire")
		return resources.Budget{}, func() { events = append(events, "release") }, nil
	}
	if _, err := prepareNativeModelWithAcquire(t.Context(), r, &spec, acquire); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(events) != "[acquire profile sample load:-1 release]" {
		t.Fatal(events)
	}
}

func ptrLayers(n int32) *int32 { return &n }

func TestFailedOffloadLoadIsRetriedAndLogged(t *testing.T) {
	var output bytes.Buffer
	old := log.Writer()
	log.SetOutput(&output)
	defer log.SetOutput(old)
	r := &fakeLoadRuntime{fail: true}
	current := ptrLayers(8)
	pending := false
	if err := adjustModelLayers(t.Context(), r, 42, "generation", "model", &current, &pending, fixedLayerPolicy(-1)); err == nil {
		t.Fatal("expected load failure")
	}
	if !pending || *current != 8 {
		t.Fatalf("pending=%v current=%d", pending, *current)
	}
	r.fail = false
	if err := adjustModelLayers(t.Context(), r, 43, "generation", "model", &current, &pending, fixedLayerPolicy(8)); err != nil {
		t.Fatal(err)
	}
	if pending || *current != 8 || len(r.loads) != 2 {
		t.Fatalf("pending=%v loads=%v", pending, r.loads)
	}
	for _, field := range []string{"request_id=42 operation=generation model=\"model\" selected_layers_requested=-1 actual_layers=unknown status=failure", "request_id=43 operation=generation model=\"model\" selected_layers_requested=8 actual_layers=unknown status=success"} {
		if !strings.Contains(output.String(), field) {
			t.Fatalf("missing %s: %s", field, output.String())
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
