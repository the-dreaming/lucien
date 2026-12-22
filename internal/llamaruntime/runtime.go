package llamaruntime

import (
	"errors"
	"fmt"
	"path/filepath"
	"sync"
)

const LibraryDirectoryEnv = "LUCIEN_LLAMA_LIB"

type backendInitializer struct {
	mu         sync.Mutex
	path       string
	err        error
	started    bool
	static     bool
	load       func(string) error
	initialize func() error
}

func (b *backendInitializer) initializeAt(path string) error {
	absolute := ""
	if !b.static {
		if path == "" {
			return fmt.Errorf("%s must point to the llama.cpp shared library directory", LibraryDirectoryEnv)
		}
		var err error
		absolute, err = filepath.Abs(path)
		if err != nil {
			return err
		}
		absolute = filepath.Clean(absolute)
	}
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

// Initialize loads the pinned llama.cpp ABI once for the lifetime of the process.
// The backend remains loaded so one engine cannot invalidate another engine's models.
func Initialize() error {
	return initializeProcessBackend()
}
