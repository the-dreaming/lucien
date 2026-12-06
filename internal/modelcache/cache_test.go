package modelcache

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestResolve(t *testing.T) {
	for _, tc := range []struct{ uri, url, name string }{
		{"hf://Qwen/model/file.gguf", "https://huggingface.co/Qwen/model/resolve/main/file.gguf?download=true", filepath.Join("model", "file.gguf")},
		{"hf://Qwen/model@revision/sub/file.gguf", "https://huggingface.co/Qwen/model/resolve/revision/sub/file.gguf?download=true", filepath.Join("model", "file.gguf")},
		{"https://huggingface.co/Qwen/model/blob/main/file.gguf", "https://huggingface.co/Qwen/model/resolve/main/file.gguf?download=true", filepath.Join("model", "file.gguf")},
		{"https://example.com/file.gguf?token=x", "https://example.com/file.gguf?token=x", "file.gguf"},
	} {
		got, err := Resolve(tc.uri)
		if err != nil || got.URL != tc.url || got.Name != tc.name {
			t.Errorf("Resolve(%q) = %+v, %v", tc.uri, got, err)
		}
	}
	for _, uri := range []string{"file:///tmp/model.gguf", "hf://owner/model", "hf://owner/model/../file.gguf", "https://example.com/", "hf://owner/../file.gguf"} {
		if _, err := Resolve(uri); err == nil {
			t.Errorf("accepted %q", uri)
		}
	}
}

func TestDownloadAndVerify(t *testing.T) {
	content := []byte("GGUF model bytes")
	sum := fmt.Sprintf("%x", sha256.Sum256(content))
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write(content) }))
	defer server.Close()
	root := t.TempDir()
	source := Source{URL: server.URL, Name: filepath.Join("repo", "model.gguf")}
	var downloaded, total int64
	got, err := Download(context.Background(), server.Client(), root, source, sum, func(n, size int64) { downloaded, total = n, size })
	if err != nil || got != sum {
		t.Fatalf("download: %s, %v", got, err)
	}
	if downloaded != int64(len(content)) || total != int64(len(content)) {
		t.Fatalf("progress=%d/%d", downloaded, total)
	}
	filename := filepath.Join(root, source.Name)
	if _, err := Download(context.Background(), server.Client(), root, source, "invalid", nil); err == nil {
		t.Fatal("accepted invalid checksum")
	}
	if got, err := Verify(filename, sum); err != nil || got != sum {
		t.Fatalf("existing model changed: %s, %v", got, err)
	}
	files, err := os.ReadDir(filepath.Dir(filename))
	if err != nil || len(files) != 1 {
		t.Fatalf("temporary files remain: %v %v", files, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Download(ctx, server.Client(), root, source, sum, nil); err == nil {
		t.Fatal("ignored cancellation")
	}
	if _, err := Download(context.Background(), server.Client(), root, Source{URL: server.URL, Name: filepath.Join("..", "escape")}, sum, nil); err == nil {
		t.Fatal("accepted cache traversal")
	}
}
