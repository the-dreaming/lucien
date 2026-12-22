package llamaruntime

import (
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestNativeInitialize(t *testing.T) {
	if os.Getenv("LUCIEN_TEST_NATIVE") == "" && os.Getenv(LibraryDirectoryEnv) == "" {
		t.Skip("set LUCIEN_TEST_NATIVE or " + LibraryDirectoryEnv + " to test native initialization")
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

func TestStaticBackendInitializer(t *testing.T) {
	var loads, starts int
	backend := backendInitializer{static: true, load: func(path string) error {
		if path != "" {
			t.Errorf("static load received path %q", path)
		}
		loads++
		return nil
	}, initialize: func() error { starts++; return nil }}
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := backend.initializeAt("ignored"); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if loads != 1 || starts != 1 {
		t.Fatalf("load=%d init=%d", loads, starts)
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
	initFailure := errors.New("init failed")
	starts := 0
	static := backendInitializer{static: true, load: func(string) error { return nil }, initialize: func() error { starts++; return initFailure }}
	for range 2 {
		if err := static.initializeAt(""); !errors.Is(err, initFailure) {
			t.Fatalf("error: %v", err)
		}
	}
	if starts != 1 {
		t.Fatalf("init called %d times", starts)
	}
}
