package modelcache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
)

type Source struct {
	URL  string
	Name string
}

func Resolve(raw string) (Source, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return Source{}, err
	}
	if u.User != nil || u.Host == "" {
		return Source{}, errors.New("invalid model URL")
	}
	parts := strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	var owner, repo, revision, file string
	switch u.Scheme {
	case "hf":
		if len(parts) < 2 {
			return Source{}, errors.New("invalid Hugging Face model URL")
		}
		owner = u.Host
		repo, revision, _ = strings.Cut(parts[0], "@")
		if revision == "" {
			revision = "main"
		}
		file = strings.Join(parts[1:], "/")
	case "http", "https":
		if !strings.EqualFold(u.Hostname(), "huggingface.co") {
			name := path.Base(u.Path)
			if name == "." || name == "/" || name == "" {
				return Source{}, errors.New("model URL has no filename")
			}
			return Source{URL: u.String(), Name: name}, nil
		}
		if len(parts) < 5 || (parts[2] != "resolve" && parts[2] != "blob") {
			return Source{}, errors.New("invalid Hugging Face model URL")
		}
		owner, repo, revision, file = parts[0], parts[1], parts[3], strings.Join(parts[4:], "/")
	default:
		return Source{}, fmt.Errorf("unsupported model URL scheme %q", u.Scheme)
	}
	if owner == "" || repo == "" || revision == "" || file == "" {
		return Source{}, errors.New("invalid Hugging Face model URL")
	}
	for _, component := range strings.Split(file, "/") {
		if component == "" || component == "." || component == ".." {
			return Source{}, errors.New("invalid model file path")
		}
	}
	if repo == "." || repo == ".." || strings.ContainsAny(repo, `/\\`) {
		return Source{}, errors.New("invalid model repository")
	}
	urlPath, err := url.JoinPath("https://huggingface.co", owner, repo, "resolve", revision, file)
	if err != nil {
		return Source{}, err
	}
	return Source{URL: urlPath + "?download=true", Name: filepath.Join(repo, path.Base(file))}, nil
}

func Verify(filename, expected string) (string, error) {
	file, err := os.Open(filename)
	if err != nil {
		return "", err
	}
	defer file.Close()
	magic := make([]byte, 4)
	if _, err := io.ReadFull(file, magic); err != nil || string(magic) != "GGUF" {
		return "", errors.New("invalid GGUF header")
	}
	hash := sha256.New()
	if _, err := hash.Write(magic); err != nil {
		return "", err
	}
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	actual := hex.EncodeToString(hash.Sum(nil))
	if expected != "" && !strings.EqualFold(expected, actual) {
		return "", fmt.Errorf("model checksum mismatch: got %s", actual)
	}
	return actual, nil
}

type Progress func(downloaded, total int64)

type progressReader struct {
	reader     io.Reader
	downloaded int64
	total      int64
	progress   Progress
}

func (r *progressReader) Read(buffer []byte) (int, error) {
	n, err := r.reader.Read(buffer)
	r.downloaded += int64(n)
	if n > 0 && r.progress != nil {
		r.progress(r.downloaded, r.total)
	}
	return n, err
}

func Download(ctx context.Context, client *http.Client, root string, source Source, expected string, progress Progress) (string, error) {
	if client == nil {
		client = http.DefaultClient
	}
	if source.Name == "" || filepath.IsAbs(source.Name) || filepath.Clean(source.Name) != source.Name || strings.HasPrefix(source.Name, ".."+string(filepath.Separator)) || source.Name == ".." {
		return "", errors.New("invalid model cache path")
	}
	dest := filepath.Join(root, source.Name)
	if err := os.MkdirAll(filepath.Dir(dest), 0700); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, source.URL, nil)
	if err != nil {
		return "", err
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download model: HTTP %d", resp.StatusCode)
	}
	file, err := os.CreateTemp(filepath.Dir(dest), ".model-*")
	if err != nil {
		return "", err
	}
	tmp := file.Name()
	defer os.Remove(tmp)
	reader := &progressReader{reader: resp.Body, total: resp.ContentLength, progress: progress}
	_, copyErr := io.Copy(file, reader)
	closeErr := file.Close()
	if copyErr != nil {
		return "", copyErr
	}
	if closeErr != nil {
		return "", closeErr
	}
	checksum, err := Verify(tmp, expected)
	if err != nil {
		return "", err
	}
	if err := os.Rename(tmp, dest); err != nil {
		return "", err
	}
	return checksum, nil
}
