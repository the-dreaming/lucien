//go:build lucien_static && darwin && arm64 && !ios && cgo && ffi_static

package llamaruntime

import "github.com/the-dreaming/yzma/pkg/llama"

var processBackend = backendInitializer{
	static:     true,
	load:       func(string) error { return llama.LoadStatic() },
	initialize: llama.Init,
}

func initializeProcessBackend() error { return processBackend.initializeAt("") }
