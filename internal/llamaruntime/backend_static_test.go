//go:build lucien_static && darwin && arm64 && !ios && cgo && ffi_static

package llamaruntime

import (
	"os"
	"sync"
	"testing"
)

func TestStaticNativeConcurrentInitialize(t *testing.T) {
	if os.Getenv("LUCIEN_TEST_NATIVE") == "" {
		t.Skip("set LUCIEN_TEST_NATIVE to test the linked backend")
	}
	t.Setenv(LibraryDirectoryEnv, "/does/not/exist")
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := Initialize(); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}
