package llamaruntime

import (
	"context"
	"errors"
	"fmt"

	"github.com/the-dreaming/yzma/pkg/llama"
)

type Context struct {
	handle  llama.Context
	model   *Model
	request context.Context
}

func (c *Context) NEmbdOut() int32 { return llama.ModelNEmbdOut(c.model.handle) }
func (c *Context) GetEmbeddings(index int32) ([]float32, error) {
	return llama.GetEmbeddingsIth(c.handle, index, c.NEmbdOut())
}
func (c *Context) GetLogits(index int32) ([]float32, error) {
	return llama.GetLogitsIth(c.handle, index, int(llama.VocabNTokens(llama.ModelGetVocab(c.model.handle))))
}
func (c *Context) status(operation string, status int32, err error) error {
	if err != nil {
		return err
	}
	if status != 0 {
		if err := c.request.Err(); err != nil {
			return err
		}
		return fmt.Errorf("%s returned native status %d", operation, status)
	}
	return c.request.Err()
}

type Batch struct {
	handle llama.Batch
	closed bool
}

func NewBatch(size int32, sequences int32) (*Batch, error) {
	if size <= 0 || sequences <= 0 {
		return nil, errors.New("invalid batch capacity")
	}
	return &Batch{handle: llama.BatchInit(size, 0, sequences)}, nil
}
func (b *Batch) Add(token Token, position int32, sequence int32, output bool) error {
	if b.closed {
		return errors.New("batch is closed")
	}
	return b.handle.Add(token, llama.Pos(position), []llama.SeqId{llama.SeqId(sequence)}, output)
}
func BatchFromTokens(tokens []Token, position int32, sequence int32, output bool) (*Batch, error) {
	batch, err := NewBatch(int32(len(tokens)), 1)
	if err != nil {
		return nil, err
	}
	for i, token := range tokens {
		if err := batch.Add(token, position+int32(i), sequence, output && i == len(tokens)-1); err != nil {
			batch.Close()
			return nil, err
		}
	}
	return batch, nil
}
func (b *Batch) Close() error {
	if b.closed {
		return nil
	}
	b.closed = true
	return llama.BatchFree(b.handle)
}
func (b *Batch) Encode(c *Context) error {
	if b.closed {
		return errors.New("batch is closed")
	}
	if err := c.request.Err(); err != nil {
		return err
	}
	status, err := llama.Encode(c.handle, b.handle)
	return c.status("encode", status, err)
}
func (b *Batch) Decode(c *Context) error {
	if b.closed {
		return errors.New("batch is closed")
	}
	if err := c.request.Err(); err != nil {
		return err
	}
	status, err := llama.Decode(c.handle, b.handle)
	return c.status("decode", status, err)
}
