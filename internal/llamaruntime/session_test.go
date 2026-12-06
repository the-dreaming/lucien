package llamaruntime

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func testRuntime(t *testing.T) *Runtime {
	t.Helper()
	r := &Runtime{directory: t.TempDir(), gate: make(chan struct{}, 1), models: map[string]*Model{"test": {layers: 0}}}
	r.gate <- struct{}{}
	return r
}

func TestRuntimeCancelledWaiter(t *testing.T) {
	r := testRuntime(t)
	if err := r.acquire(context.Background()); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if err := r.acquire(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("wait error: %v", err)
	}
	r.release()
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if err := r.acquire(context.Background()); err == nil {
		t.Fatal("closed runtime acquired")
	}
}

func TestRuntimeCloseWaitsForOperation(t *testing.T) {
	r := testRuntime(t)
	started, finish, done := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	zero := int32(0)
	go func() {
		done <- r.WithModel(context.Background(), LoadModelRequest{Name: "test", Layers: &zero}, func(context.Context, *Task) error { close(started); <-finish; return nil })
	}()
	<-started
	closed := make(chan error, 1)
	go func() { closed <- r.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned before operation: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	close(finish)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if err := <-closed; err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := r.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}

func TestModelPathResolution(t *testing.T) {
	r := testRuntime(t)
	for _, repo := range []string{"one", "two"} {
		dir := filepath.Join(r.directory, repo)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "model.gguf"), []byte("GGUF"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := r.modelPath("model.gguf"); err == nil {
		t.Fatal("accepted ambiguous basename")
	}
	if path, err := r.modelPath(filepath.Join("one", "model.gguf")); err != nil || path != filepath.Join("one", "model.gguf") {
		t.Fatalf("path=%q error=%v", path, err)
	}
	for _, name := range []string{"../escape", filepath.Join(r.directory, "absolute"), ""} {
		if _, err := r.modelPath(name); err == nil {
			t.Fatalf("accepted %q", name)
		}
	}
}
