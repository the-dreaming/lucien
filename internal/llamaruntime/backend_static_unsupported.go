//go:build lucien_static && (!darwin || !arm64 || ios || !cgo || !ffi_static)

package llamaruntime

// A compile-time error prevents accidental fallback to dynamic loading.
var _ = lucien_static_requires_darwin_arm64_cgo_and_ffi_static

func initializeProcessBackend() error { return nil }
