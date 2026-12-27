package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBudgetNeverRunsQueue(t *testing.T) {
	s := NewServer(PhotoCraftSpec())
	s.tasks = []TaskRecord{{TaskID: "job", OrganizationID: "org", UserID: "user", Status: "queued"}}
	invoke := func(name, user string, args map[string]any, status int, want string) {
		t.Helper()
		raw, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": map[string]any{"name": name, "arguments": args}})
		req := httptest.NewRequest("POST", "/mcp", bytes.NewReader(raw))
		req.Header.Set("X-User-Id", user)
		req.Header.Set("X-Organization-Id", "org")
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, req)
		if rec.Code != status || !strings.Contains(rec.Body.String(), want) {
			t.Fatal(rec.Code, rec.Body.String())
		}
		if len(s.tasks) != 1 || s.tasks[0].Status != "queued" || len(s.wakeCh) != 0 {
			t.Fatal("quote changed queue")
		}
	}
	invoke("photocraft.budget", "user", map[string]any{}, 404, "TOOL_NOT_FOUND")
	if len(s.Spec.Tools) != 8 || len(s.tasks) != 1 || s.tasks[0].Status != "queued" {
		t.Fatal("unexpected tool list or queue mutation")
	}
}

func TestDashboardRejectsBudgetBeforeQueueChanges(t *testing.T) {
	s := NewServer(PhotoCraftSpec())
	s.IsStopped = func(context.Context) bool { return true }
	s.tasks = []TaskRecord{{TaskID: "preserved", Status: "queued"}}
	for _, field := range []string{"budget_limit", "budget_per_call", "total_budget", "budget_unit", "price_ceiling", "budget", "points", "platform_points", "quote_id", "approved", "approval", "approval_id", "budget_approved"} {
		for _, prefix := range []string{"", "params."} {
			data := map[string]any{field: nil}
			if prefix != "" {
				data = map[string]any{"params": data}
			}
			raw, _ := json.Marshal(data)
			req := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewReader(raw))
			req.Header.Set("X-User-Id", "user")
			req.Header.Set("X-Organization-Id", "org")
			w := httptest.NewRecorder()
			s.ServeHTTP(w, req)
			if w.Code != 400 || !strings.Contains(w.Body.String(), "unsupported_parameter") || !strings.Contains(w.Body.String(), `"field":"`+prefix+field+`"`) || len(s.tasks) != 1 || s.tasks[0].Status != "queued" || len(s.wakeCh) != 0 {
				t.Fatal(prefix+field, w.Code, w.Body.String())
			}
		}
	}
}

func TestFrozenBudgetCannotDispatchOrRetry(t *testing.T) {
	s := NewServer(PhotoCraftSpec())
	calls := make(chan string, 8)
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Params struct{ Name string } }
		json.NewDecoder(r.Body).Decode(&req)
		calls <- req.Params.Name
		w.Write([]byte(`{"result":{"state":"retryable","operation_id":"op_keep"}}`))
	}))
	defer engine.Close()
	s.UpstreamMCPURL = engine.URL
	for _, field := range []string{"budget_limit", "approval_id"} {
		for _, status := range []string{"queued", "running"} {
			s.tasks = []TaskRecord{{TaskID: "preserved", Status: status, Params: map[string]any{field: nil}, Result: map[string]any{"upstream_operation_id": "op_keep"}}}
			before, _ := json.Marshal(s.tasks)
			s.StepQueue(context.Background())
			after, _ := json.Marshal(s.tasks)
			if !bytes.Equal(before, after) {
				t.Fatal("legacy order mutated")
			}
			if status == "running" && (len(calls) != 1 || <-calls != "photocraft.operation.get") {
				t.Fatal("expected status only")
			}
			if len(calls) != 0 {
				t.Fatal("unexpected execution")
			}
		}
	}
}

func TestPollRequiresMatchingOperationReceipt(t *testing.T) {
	for _, tc := range []struct {
		name       string
		status     int
		body, want string
	}{
		{"rpc", 200, `{"error":{"code":-32603}}`, "running"},
		{"permission", 200, `{"result":{"isError":true,"structuredContent":{"operation_id":"op_keep","state":"failed"}}}`, "running"},
		{"unavailable", 503, `{"result":{"operation_id":"op_keep","state":"completed"}}`, "running"},
		{"missing", 200, `{"result":{"state":"completed"}}`, "running"},
		{"unrelated", 200, `{"result":{"operation_id":"op_other","state":"retryable"}}`, "running"},
		{"confirmed", 200, `{"result":{"operation_id":"op_keep","state":"failed"}}`, "failed"},
		{"completed", 200, `{"result":{"operation_id":"op_keep","state":"completed"}}`, "succeeded"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var rpc struct {
					Params struct {
						Name      string
						Arguments map[string]any
					}
				}
				if json.NewDecoder(r.Body).Decode(&rpc) != nil || rpc.Params.Name != "photocraft.operation.get" || rpc.Params.Arguments["operation_id"] != "op_keep" {
					t.Error("expected lookup of original operation only")
				}
				w.WriteHeader(tc.status)
				w.Write([]byte(tc.body))
			}))
			defer engine.Close()
			s := NewServer(PhotoCraftSpec())
			s.UpstreamMCPURL = engine.URL
			s.tasks = []TaskRecord{{TaskID: "original", Status: "running", Result: map[string]any{"upstream_operation_id": "op_keep"}}}
			before, _ := json.Marshal(s.tasks)
			s.StepQueue(context.Background())
			after, _ := json.Marshal(s.tasks)
			if s.tasks[0].Status != tc.want || (tc.want == "running" && !bytes.Equal(before, after)) {
				t.Fatal(string(after))
			}
		})
	}
}
