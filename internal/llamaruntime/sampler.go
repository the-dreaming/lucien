package llamaruntime

import (
	"errors"
	"time"

	"github.com/the-dreaming/yzma/pkg/llama"
)

type SamplerParams struct {
	Seed                                                                      uint32
	Temperature, TopP, MinP, RepeatPenalty, FrequencyPenalty, PresencePenalty float32
	TopK, RepeatLastN                                                         int32
}

func DefaultSamplerParams() SamplerParams {
	return SamplerParams{Temperature: 0.8, TopK: 40, TopP: 0.95, MinP: 0.05, RepeatPenalty: 1.1, RepeatLastN: 64}
}

type Sampler struct{ handle llama.Sampler }

func NewSampler(model *Model, params SamplerParams) (*Sampler, error) {
	chain := llama.SamplerChainInit(llama.SamplerChainDefaultParams())
	if chain == 0 {
		return nil, errors.New("cannot initialize sampler chain")
	}
	add := func(sampler llama.Sampler) bool {
		if sampler == 0 {
			llama.SamplerFree(chain)
			return false
		}
		llama.SamplerChainAdd(chain, sampler)
		return true
	}
	if params.RepeatPenalty != 1 || params.FrequencyPenalty != 0 || params.PresencePenalty != 0 {
		if !add(llama.SamplerInitPenalties(llama.VocabNTokens(llama.ModelGetVocab(model.handle)), params.RepeatLastN, params.RepeatPenalty, params.FrequencyPenalty, params.PresencePenalty)) {
			return nil, errors.New("cannot initialize penalty sampler")
		}
	}
	if params.TopK > 0 && !add(llama.SamplerInitTopK(params.TopK)) {
		return nil, errors.New("cannot initialize top-k sampler")
	}
	if params.TopP < 1 && !add(llama.SamplerInitTopP(params.TopP, 1)) {
		return nil, errors.New("cannot initialize top-p sampler")
	}
	if params.MinP > 0 && !add(llama.SamplerInitMinP(params.MinP, 1)) {
		return nil, errors.New("cannot initialize min-p sampler")
	}
	if params.Temperature > 0 && !add(llama.SamplerInitTemp(params.Temperature)) {
		return nil, errors.New("cannot initialize temperature sampler")
	}
	seed := params.Seed
	if seed == 0 {
		seed = uint32(time.Now().Unix())
	}
	var final llama.Sampler
	if params.Temperature == 0 {
		final = llama.SamplerInitGreedy()
	} else {
		final = llama.SamplerInitDist(seed)
	}
	if !add(final) {
		return nil, errors.New("cannot initialize final sampler")
	}
	return &Sampler{handle: chain}, nil
}
func (s *Sampler) Sample(ctx *Context, index int32) (Token, error) {
	if err := ctx.request.Err(); err != nil {
		return 0, err
	}
	token := llama.SamplerSample(s.handle, ctx.handle, index)
	if token < 0 {
		return 0, errors.New("native sampler returned an invalid token")
	}
	return token, nil
}
func (s *Sampler) Close() error {
	if s.handle != 0 {
		llama.SamplerFree(s.handle)
		s.handle = 0
	}
	return nil
}
