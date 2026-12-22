//go:build !lucien_static

package llamaruntime

import (
	"github.com/the-dreaming/yzma/pkg/llama"
	"os"
)

var processBackend = backendInitializer{load: llama.Load, initialize: llama.Init}

func initializeProcessBackend() error {
	return processBackend.initializeAt(os.Getenv(LibraryDirectoryEnv))
}
