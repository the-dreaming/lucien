package llamaruntime

import (
	"errors"
	"math"

	"github.com/the-dreaming/yzma/pkg/llama"
)

type PoolingType int32

func (p PoolingType) String() string {
	switch llama.PoolingType(p) {
	case llama.PoolingTypeNone:
		return "none"
	case llama.PoolingTypeMean:
		return "mean"
	case llama.PoolingTypeCLS:
		return "cls"
	case llama.PoolingTypeLast:
		return "last"
	case llama.PoolingTypeRank:
		return "rank"
	default:
		return "unspecified"
	}
}
func (c *Context) PoolingType() PoolingType { return PoolingType(llama.GetPoolingType(c.handle)) }

func (c *Context) Embedding(text string) ([]float32, error) {
	tokens, err := c.model.Tokenize(text, TokenizeOptions{AddSpecial: true})
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return make([]float32, c.NEmbdOut()), nil
	}
	if len(tokens) > int(llama.NCtx(c.handle)) || len(tokens) > int(llama.NBatch(c.handle)) {
		return nil, errors.New("embedding input exceeds context budget")
	}
	batch, err := NewBatch(int32(len(tokens)), 1)
	if err != nil {
		return nil, err
	}
	defer batch.Close()
	for i, token := range tokens {
		if err := batch.Add(token, int32(i), 0, i == len(tokens)-1); err != nil {
			return nil, err
		}
	}
	if llama.ModelHasEncoder(c.model.handle) {
		err = batch.Encode(c)
	} else {
		err = batch.Decode(c)
	}
	if err != nil {
		return nil, err
	}
	var vector []float32
	if c.PoolingType() == PoolingType(llama.PoolingTypeNone) {
		vector, err = c.GetEmbeddings(int32(len(tokens) - 1))
	} else {
		vector, err = llama.GetEmbeddingsSeq(c.handle, 0, c.NEmbdOut())
	}
	if err != nil {
		return nil, err
	}
	if len(vector) != int(c.NEmbdOut()) || len(vector) == 0 {
		return nil, errors.New("embedding model returned invalid dimensions")
	}
	result := append([]float32(nil), vector...)
	var sum float64
	for _, value := range result {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return nil, errors.New("embedding model returned non-finite values")
		}
		sum += float64(value) * float64(value)
	}
	if sum > 0 {
		norm := math.Sqrt(sum)
		for i := range result {
			result[i] = float32(float64(result[i]) / norm)
		}
	}
	return result, nil
}
