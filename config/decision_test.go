package config

import "testing"

func TestDecisionConfigValidate(t *testing.T) {
	negative := int32(-2)
	for _, tc := range []struct {
		name      string
		cfg       DecisionConfig
		wantError bool
	}{
		{"default", DefaultDecisionConfig(), false},
		{"valid", DecisionConfig{URI: "https://example.com/laya.gguf"}, false},
		{"missing URI", DecisionConfig{}, true},
		{"invalid URI", DecisionConfig{URI: "file:///tmp/laya.gguf"}, true},
		{"invalid checksum", DecisionConfig{URI: "https://example.com/laya.gguf", SHA256: "bad"}, true},
		{"negative threads", DecisionConfig{URI: "https://example.com/laya.gguf", Threads: -1}, true},
		{"invalid layers", DecisionConfig{URI: "https://example.com/laya.gguf", GPULayers: &negative}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.cfg.Validate(); (err != nil) != tc.wantError {
				t.Fatalf("Validate() = %v, wantError %t", err, tc.wantError)
			}
		})
	}
}
