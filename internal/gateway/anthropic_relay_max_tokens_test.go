package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/catalog"
	"github.com/yetone/magpie/internal/provider"
)

// A native Anthropic Messages relay request that omits max_tokens (or sends a
// non-positive one) — such as the built-in chat page's ask — gets the model's
// own output limit (askedOutput), else defaultMaxTokens (#8937). A positive
// limit the client named goes through untouched.
func TestAnthropicRelayMaxTokens(t *testing.T) {
	fresh(t)
	var mu sync.Mutex
	var asked map[string]any
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var q map[string]any
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &q)
		mu.Lock()
		asked = q
		mu.Unlock()
		mt, ok := q["max_tokens"].(float64)
		if !ok || mt <= 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"type":"error","error":{"type":"invalid_request_error","message":"body -> max_tokens: Field required"}}`)
			return
		}
		if q["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n"+
				"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
				"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n"+
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	}))
	t.Cleanup(up.Close)

	const known = "claude-sonnet-4-5"
	_ = os.MkdirAll(filepath.Dir(catalog.CachePath()), 0o755)
	if err := os.WriteFile(catalog.CachePath(), []byte(`{"anthropic":{"id":"anthropic","models":{
		"claude-sonnet-4-5":{"id":"claude-sonnet-4-5","limit":{"context":200000,"output":64000}}}}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	catalog.Reset()
	t.Cleanup(catalog.Reset)

	if err := provider.Save(provider.Provider{
		ID:        "a",
		Name:      "A",
		Key:       "k",
		Models:    []string{"set", known, "mystery-9"},
		Anthropic: up.URL + "/v1",
		BaseAPI:   "anthropic",
	}); err != nil {
		t.Fatal(err)
	}
	if err := provider.SetModelOutput("a/set", 65536); err != nil {
		t.Fatal(err)
	}

	s := New()
	for _, tc := range []struct {
		name string
		body string
		want int
	}{
		{"missing uses user max output", `{"model":"a/set","messages":[{"role":"user","content":"hi"}]}`, 65536},
		{"missing streamed uses user max output", `{"model":"a/set","messages":[{"role":"user","content":"hi"}],"stream":true}`, 65536},
		{"missing uses catalog output", `{"model":"a/` + known + `","messages":[{"role":"user","content":"hi"}]}`, 64000},
		{"missing unknown falls back to default", `{"model":"a/mystery-9","messages":[{"role":"user","content":"hi"}]}`, defaultMaxTokens},
		{"zero gets filled", `{"model":"a/mystery-9","max_tokens":0,"messages":[{"role":"user","content":"hi"}]}`, defaultMaxTokens},
		{"negative gets filled", `{"model":"a/mystery-9","max_tokens":-5,"messages":[{"role":"user","content":"hi"}]}`, defaultMaxTokens},
		{"null gets filled", `{"model":"a/mystery-9","max_tokens":null,"messages":[{"role":"user","content":"hi"}]}`, defaultMaxTokens},
		{"positive client limit untouched", `{"model":"a/set","max_tokens":256,"messages":[{"role":"user","content":"hi"}]}`, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mu.Lock()
			asked = nil
			mu.Unlock()
			if code, raw := postJSON(t, s, "/v1/messages", tc.body); code != http.StatusOK {
				t.Fatalf("status %d, want 200: %s", code, raw)
			}
			mu.Lock()
			mt, _ := asked["max_tokens"].(float64)
			mu.Unlock()
			if int(mt) != tc.want {
				t.Fatalf("upstream max_tokens = %d, want %d", int(mt), tc.want)
			}
		})
	}
}
