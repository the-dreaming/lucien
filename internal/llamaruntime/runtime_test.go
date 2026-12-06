package llamaruntime

import (
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestNativeInitialize(t *testing.T) {
	if os.Getenv(LibraryDirectoryEnv) == "" {
		t.Skip("set " + LibraryDirectoryEnv + " to test native initialization")
	}
	if err := Initialize(); err != nil {
		t.Fatal(err)
	}
	if err := Initialize(); err != nil {
		t.Fatal(err)
	}
}

func TestBackendInitializerConcurrent(t *testing.T) {
	var loads, starts int
	backend := backendInitializer{
		load:       func(string) error { loads++; return nil },
		initialize: func() error { starts++; return nil },
	}
	path := t.TempDir()
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := backend.initializeAt(path); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if loads != 1 || starts != 1 {
		t.Fatalf("load=%d init=%d", loads, starts)
	}
	if err := backend.initializeAt(filepath.Join(path, "other")); err == nil {
		t.Fatal("accepted different directory")
	}
}

func TestBackendInitializerFailure(t *testing.T) {
	failure := errors.New("load failed")
	calls := 0
	backend := backendInitializer{load: func(string) error { calls++; return failure }, initialize: func() error { t.Fatal("unexpected init"); return nil }}
	if err := backend.initializeAt(""); err == nil {
		t.Fatal("empty directory accepted")
	}
	path := t.TempDir()
	for range 2 {
		if err := backend.initializeAt(path); !errors.Is(err, failure) {
			t.Fatalf("error: %v", err)
		}
	}
	if calls != 1 {
		t.Fatalf("load called %d times", calls)
	}
}
