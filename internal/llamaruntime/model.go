package llamaruntime

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/the-dreaming/yzma/pkg/llama"
)

type Token = llama.Token

var ErrKeyNotFound = errors.New("model metadata key not found")

type Model struct {
	sync.Mutex
	handle llama.Model
	layers int32
}

func (m *Model) close() error {
	if m.handle == 0 {
		return nil
	}
	err := llama.ModelFree(m.handle)
	m.handle = 0
	return err
}
func (m *Model) MetaValue(key string) (string, error) {
	value, ok := llama.ModelMetaValStr(m.handle, key)
	if !ok {
		return "", fmt.Errorf("%w: %s", ErrKeyNotFound, key)
	}
	return value, nil
}
func (m *Model) MetaCount() int { return int(llama.ModelMetaCount(m.handle)) }
func (m *Model) MetaKey(index int) (string, error) {
	value, ok := llama.ModelMetaKeyByIndex(m.handle, int32(index))
	if !ok {
		return "", ErrKeyNotFound
	}
	return value, nil
}
func (m *Model) ContextSize() int32 { return int32(llama.ModelNCtxTrain(m.handle)) }
func (m *Model) HasChatTemplate() bool {
	_, err := m.MetaValue("tokenizer.chat_template")
	return err == nil
}
func (m *Model) IsEOG(token Token) bool {
	return llama.VocabIsEOG(llama.ModelGetVocab(m.handle), token)
}

type TokenizeOptions struct{ AddSpecial, ParseSpecial bool }

func DefaultTokenizeOptions() TokenizeOptions {
	return TokenizeOptions{AddSpecial: true, ParseSpecial: true}
}
func (m *Model) Tokenize(text string, options TokenizeOptions) ([]Token, error) {
	if strings.ContainsRune(text, 0) {
		return nil, errors.New("model input contains a NUL byte")
	}
	return llama.Tokenize(llama.ModelGetVocab(m.handle), text, options.AddSpecial, options.ParseSpecial), nil
}

type DetokenizeOptions struct{ Special bool }

func DefaultDetokenizeOptions() DetokenizeOptions { return DetokenizeOptions{Special: true} }
func (m *Model) Detokenize(tokens []Token, options DetokenizeOptions) (string, error) {
	var output strings.Builder
	for _, token := range tokens {
		buffer := make([]byte, 128)
		n := llama.TokenToPiece(llama.ModelGetVocab(m.handle), token, buffer, 0, options.Special)
		if n < 0 {
			buffer = make([]byte, -n)
			n = llama.TokenToPiece(llama.ModelGetVocab(m.handle), token, buffer, 0, options.Special)
		} else if int(n) > len(buffer) {
			buffer = make([]byte, n)
			n = llama.TokenToPiece(llama.ModelGetVocab(m.handle), token, buffer, 0, options.Special)
		}
		if n < 0 || int(n) > len(buffer) {
			return "", errors.New("invalid token piece size")
		}
		output.Write(buffer[:n])
	}
	return output.String(), nil
}

type ChatMessage struct{ Role, Content string }

func ApplyTemplateWithModel(model *Model, template string, messages []ChatMessage, assistant bool) (string, error) {
	if template == "" {
		var err error
		template, err = model.MetaValue("tokenizer.chat_template")
		if err != nil {
			return "", err
		}
	}
	chat := make([]llama.ChatMessage, len(messages))
	for i, message := range messages {
		if strings.ContainsRune(message.Content, 0) || strings.ContainsRune(message.Role, 0) {
			return "", errors.New("chat message contains a NUL byte")
		}
		chat[i] = llama.NewChatMessage(message.Role, message.Content)
	}
	buffer := make([]byte, 4096)
	n := llama.ChatApplyTemplate(template, chat, assistant, buffer)
	if n > int32(len(buffer)) {
		buffer = make([]byte, n)
		n = llama.ChatApplyTemplate(template, chat, assistant, buffer)
	}
	if n < 0 || int(n) > len(buffer) {
		return "", errors.New("apply model chat template failed")
	}
	return string(buffer[:n]), nil
}
