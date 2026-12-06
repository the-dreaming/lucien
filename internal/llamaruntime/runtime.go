package llamaruntime

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/hybridgroup/yzma/pkg/llama"
)

const LibraryDirectoryEnv = "LUCIEN_LLAMA_LIB"

type backendInitializer struct {
	mu         sync.Mutex
	path       string
	err        error
	started    bool
	load       func(string) error
	initialize func() error
}

func (b *backendInitializer) initializeAt(path string) error {
	if path == "" {
		return fmt.Errorf("%s must point to the llama.cpp shared library directory", LibraryDirectoryEnv)
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	absolute = filepath.Clean(absolute)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.started {
		if b.path != absolute {
			return errors.New("llama.cpp backend has already been initialized with a different library directory")
		}
		return b.err
	}
	b.started, b.path = true, absolute
	if err := b.load(absolute); err != nil {
		b.err = fmt.Errorf("load llama.cpp libraries: %w", err)
		return b.err
	}
	if err := b.initialize(); err != nil {
		b.err = fmt.Errorf("initialize llama.cpp backend: %w", err)
		return b.err
	}
	return nil
}

var processBackend = backendInitializer{load: llama.Load, initialize: llama.Init}

// Initialize loads the pinned llama.cpp ABI once for the lifetime of the process.
// The backend remains loaded so one engine cannot invalidate another engine's models.
func Initialize() error {
	return processBackend.initializeAt(os.Getenv(LibraryDirectoryEnv))
}
