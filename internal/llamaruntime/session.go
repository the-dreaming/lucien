package llamaruntime

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/hybridgroup/yzma/pkg/llama"
)

type LoadModelRequest struct {
	Name   string
	Layers *int32
}
type ContextRequest struct {
	LoadModelRequest
	ContextSize, BatchSize, UBatchSize *uint32
	Embeddings                         *bool
	Threads                            *int32
}
type ModelFile struct{ Path string }

type Runtime struct {
	directory string
	gate      chan struct{}
	closed    bool
	models    map[string]*Model
}

type Task struct {
	model   *Model
	context *Context
}

func (t *Task) Model() *Model       { return t.model }
func (t *Task) CachedModel() *Model { return t.model }
func (t *Task) Context() *Context   { return t.context }

func New(directory string) (*Runtime, error) {
	if err := Initialize(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(directory, 0700); err != nil {
		return nil, err
	}
	r := &Runtime{directory: directory, gate: make(chan struct{}, 1), models: make(map[string]*Model)}
	r.gate <- struct{}{}
	return r, nil
}
func (r *Runtime) Path() string { return r.directory }
func (r *Runtime) acquire(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-r.gate:
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return err
	}
	if r.closed {
		r.release()
		return errors.New("native runtime is closed")
	}
	return nil
}
func (r *Runtime) release() { r.gate <- struct{}{} }

func (r *Runtime) modelPath(name string) (string, error) {
	if name == "" || filepath.IsAbs(name) || !filepath.IsLocal(name) {
		return "", errors.New("invalid model cache name")
	}
	filename := filepath.Join(r.directory, name)
	if info, err := os.Stat(filename); err == nil && info.Mode().IsRegular() {
		return name, nil
	}
	if filepath.Base(name) != name {
		return "", os.ErrNotExist
	}
	var matches []string
	err := filepath.WalkDir(r.directory, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.IsDir() && entry.Name() == name {
			relative, err := filepath.Rel(r.directory, path)
			if err != nil {
				return err
			}
			matches = append(matches, relative)
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if len(matches) == 0 {
		return "", os.ErrNotExist
	}
	if len(matches) > 1 {
		return "", fmt.Errorf("ambiguous model cache name %q", name)
	}
	return matches[0], nil
}
func (r *Runtime) GetModel(ctx context.Context, name string) (*ModelFile, error) {
	if err := r.acquire(ctx); err != nil {
		return nil, err
	}
	defer r.release()
	path, err := r.modelPath(name)
	if err != nil {
		return nil, err
	}
	return &ModelFile{Path: path}, nil
}
func (r *Runtime) load(req LoadModelRequest) (*Model, error) {
	layers := int32(-1)
	if req.Layers != nil {
		layers = *req.Layers
	}
	if model := r.models[req.Name]; model != nil {
		if model.layers == layers {
			return model, nil
		}
		if err := model.close(); err != nil {
			return nil, err
		}
		delete(r.models, req.Name)
	}
	path, err := r.modelPath(req.Name)
	if err != nil {
		return nil, err
	}
	params := llama.ModelDefaultParams()
	params.NGpuLayers = layers
	handle, err := llama.ModelLoadFromFile(filepath.Join(r.directory, path), params)
	if err != nil {
		return nil, err
	}
	if handle == 0 {
		return nil, errors.New("native model load returned a null handle")
	}
	model := &Model{handle: handle, layers: layers}
	r.models[req.Name] = model
	return model, nil
}
func (r *Runtime) LoadModel(ctx context.Context, req LoadModelRequest) (*Model, error) {
	if err := r.acquire(ctx); err != nil {
		return nil, err
	}
	defer r.release()
	return r.load(req)
}
func (r *Runtime) UnloadModel(ctx context.Context, name string) (bool, error) {
	if err := r.acquire(ctx); err != nil {
		return false, err
	}
	defer r.release()
	model := r.models[name]
	if model == nil {
		return false, nil
	}
	delete(r.models, name)
	return true, model.close()
}
func (r *Runtime) WithModel(ctx context.Context, req LoadModelRequest, fn func(context.Context, *Task) error) error {
	if err := r.acquire(ctx); err != nil {
		return err
	}
	defer r.release()
	model, err := r.load(req)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fn(ctx, &Task{model: model})
}
func (r *Runtime) WithContext(ctx context.Context, req ContextRequest, fn func(context.Context, *Task) error) error {
	return r.WithModel(ctx, req.LoadModelRequest, func(ctx context.Context, task *Task) error {
		params := llama.ContextDefaultParams()
		if req.ContextSize != nil {
			params.NCtx = *req.ContextSize
		}
		if req.BatchSize != nil {
			params.NBatch = *req.BatchSize
		}
		if req.UBatchSize != nil {
			params.NUbatch = *req.UBatchSize
		}
		if req.Embeddings != nil && *req.Embeddings {
			params.Embeddings = 1
		}
		if req.Threads != nil {
			params.NThreads = *req.Threads
			params.NThreadsBatch = *req.Threads
		}
		handle, err := llama.InitFromModel(task.model.handle, params)
		if err != nil {
			return err
		}
		if handle == 0 {
			return errors.New("native context creation returned a null handle")
		}
		defer llama.Free(handle)
		task.context = &Context{handle: handle, model: task.model, request: ctx}
		if err := ctx.Err(); err != nil {
			return err
		}
		return fn(ctx, task)
	})
}
func (r *Runtime) Close() error {
	<-r.gate
	defer r.release()
	if r.closed {
		return nil
	}
	r.closed = true
	var errs []error
	for name, model := range r.models {
		errs = append(errs, model.close())
		delete(r.models, name)
	}
	return errors.Join(errs...)
}

type GPUDevice struct{ Name string }
type GPUInformation struct {
	Backend string
	Devices []GPUDevice
}

func (r *Runtime) GPUInfo(ctx context.Context) GPUInformation {
	var result GPUInformation
	if err := r.acquire(ctx); err != nil {
		return result
	}
	defer r.release()
	for i := uint64(0); i < llama.GGMLBackendDeviceCount(); i++ {
		device := llama.GGMLBackendDeviceGet(i)
		kind := llama.GGMLBackendDevType(device)
		if kind != llama.GGMLBackendDeviceTypeGPU && kind != llama.GGMLBackendDeviceTypeIGPU {
			continue
		}
		backend := strings.ToLower(llama.GGMLBackendRegName(llama.GGMLBackendDeviceBackendReg(device)))
		if result.Backend == "" {
			result.Backend = backend
		}
		if result.Backend == backend {
			result.Devices = append(result.Devices, GPUDevice{Name: llama.GGMLBackendDeviceDescription(device)})
		}
	}
	return result
}

var _ sync.Locker = (*Model)(nil)
