package model

import (
	"errors"
	"reflect"
	"testing"

	llama "github.com/the-dreaming/lucien/internal/llamaruntime"
)

type fakeLayaMetadata struct {
	kind     string
	keys     []string
	valueErr error
	keyErr   error
}

func (m fakeLayaMetadata) MetaValue(string) (string, error) { return m.kind, m.valueErr }
func (m fakeLayaMetadata) MetaCount() int                   { return len(m.keys) }
func (m fakeLayaMetadata) MetaKey(i int) (string, error)    { return m.keys[i], m.keyErr }

func TestValidateLayaContextSize(t *testing.T) {
	for _, tc := range []struct {
		size      uint32
		modelSize int32
		wantError bool
	}{
		{512, 8192, false}, {8192, 8192, false}, {8193, 8192, true}, {512, 0, true},
	} {
		if err := validateLayaContextSize(tc.size, tc.modelSize); (err != nil) != tc.wantError {
			t.Errorf("size %d model %d: %v", tc.size, tc.modelSize, err)
		}
	}
}

func TestValidateLayaModel(t *testing.T) {
	for _, tc := range []struct {
		name      string
		metadata  fakeLayaMetadata
		wantError bool
	}{
		{"valid", fakeLayaMetadata{kind: "laya", keys: []string{"general.name"}}, false},
		{"missing type", fakeLayaMetadata{valueErr: llama.ErrKeyNotFound}, true},
		{"wrong type", fakeLayaMetadata{kind: "other"}, true},
		{"unsupported score bias", fakeLayaMetadata{kind: "laya", keys: []string{"modern-bert.decision.score_bias.3"}}, true},
		{"metadata read failure", fakeLayaMetadata{valueErr: errors.New("read failed")}, true},
		{"metadata key failure", fakeLayaMetadata{kind: "laya", keys: []string{"key"}, keyErr: errors.New("read failed")}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateLayaModel(tc.metadata)
			if (err != nil) != tc.wantError {
				t.Fatalf("validateLayaModel() = %v, want error %t", err, tc.wantError)
			}
		})
	}
}

func TestFitLayaHead(t *testing.T) {
	const sep, mask llama.Token = 2, 3
	t.Run("preserves short input", func(t *testing.T) {
		tokens := []llama.Token{1, 10, 11, sep, mask, 20, mask, 21}
		original := append([]llama.Token(nil), tokens...)
		markers := []int{4, 6}
		if err := fitLayaHead(&tokens, markers, 192, sep, mask); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(tokens, original) || !reflect.DeepEqual(markers, []int{4, 6}) {
			t.Fatalf("tokens %v, markers %v", tokens, markers)
		}
	})
	t.Run("truncates head and updates markers", func(t *testing.T) {
		tokens := []llama.Token{1}
		for i := 0; i < 30; i++ {
			tokens = append(tokens, 10)
		}
		tokens = append(tokens, sep)
		markers := []int{len(tokens)}
		tokens = append(tokens, mask)
		for i := 0; i < 20; i++ {
			tokens = append(tokens, 20)
		}
		markers = append(markers, len(tokens))
		tokens = append(tokens, mask)
		for i := 0; i < 20; i++ {
			tokens = append(tokens, 21)
		}
		if err := fitLayaHead(&tokens, markers, 32, sep, mask); err != nil {
			t.Fatal(err)
		}
		if len(tokens) != 34 || !reflect.DeepEqual(markers, []int{18, 26}) || tokens[17] != sep || tokens[18] != mask || tokens[26] != mask {
			t.Fatalf("tokens %v, markers %v", tokens, markers)
		}
	})
	t.Run("rejects invalid marker", func(t *testing.T) {
		tokens := []llama.Token{1, 10, sep, mask, 20}
		for _, markers := range [][]int{{10}, {3, 3}, {3, 5}, {2}} {
			if err := fitLayaHead(&tokens, markers, 32, sep, mask); err == nil {
				t.Errorf("accepted markers %v", markers)
			}
		}
	})
}
