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
	calls := 0
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls == 2 {
			w.Write([]byte(`{"result":{}}`))
			return
		}
		var body struct {
			Params struct {
				Name      string
				Arguments map[string]any
			}
		}
		if json.NewDecoder(r.Body).Decode(&body) != nil || body.Params.Name != budgetTool || body.Params.Arguments["tool"] != "photocraft.color_grade" || r.Header.Get("X-User-Id") != "user" || r.Header.Get("X-Organization-Id") != "org" {
			t.Error("unexpected engine dispatch")
		}
		json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"structuredContent": editQuote()}})
	}))
	defer engine.Close()
	s.UpstreamMCPURL = engine.URL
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
	operation := map[string]any{"tool": "photocraft.operation.get", "arguments": map[string]any{"operation_id": "job"}}
	invoke(budgetTool, "user", operation, 200, "free")
	invoke(budgetTool, "other", operation, 404, "OPERATION_NOT_FOUND")
	invoke(budgetTool, "user", map[string]any{"tool": budgetTool, "arguments": map[string]any{}}, 404, "tool_not_found")
	args := map[string]any{"project_id": "p", "source_revision_id": "rev", "source_artifact_id": "vfa1_00000000-0000-7000-8000-000000000001"}
	env := map[string]any{"tool": "photocraft.color_grade", "arguments": args}
	fixed := args["source_artifact_id"]
	args["source_artifact_id"] = "vfa1_bad"
	invoke(budgetTool, "user", env, 400, "arguments.source_artifact_id")
	args["source_artifact_id"] = fixed
	checks := 0
	project := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		checks++
		var a map[string]any
		if r.URL.Path != "/internal/v1/project/budget_source" || r.Method != "POST" || json.NewDecoder(r.Body).Decode(&a) != nil || a["artifact_id"] != args["source_artifact_id"] || a["revision_id"] != "rev" || a["require_write"] != true || r.Header.Get("X-User-Id") != "user" {
			t.Error("unexpected project lookup")
		}
		if checks == 3 {
			w.WriteHeader(403)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"project_id": "p", "revision_id": "rev", "can_write": true, "manifest": map[string]any{"files": []any{map[string]any{"content_ref": map[string]string{"store_id": "s", "artifact_id": "a", "version_id": strings.TrimPrefix(asString(args["source_artifact_id"]), "vfa1_")}}}}})
	}))
	defer project.Close()
	s.ProjectACL = &AppProjectACLClient{BaseURL: project.URL}
	invoke(budgetTool, "user", env, 200, "output_count")
	invoke(budgetTool, "user", env, 502, "INVALID_QUOTE")
	invoke(budgetTool, "user", env, 403, "PERMISSION_DENIED")
	if checks != 3 {
		t.Fatal("unexpected source requests", checks)
	}
	args["budget_limit"] = nil
	invoke(budgetTool, "user", env, 400, "unsupported_parameter")
	invoke("photocraft.color_grade", "user", args, 400, "unsupported_parameter")
	delete(args, "budget_limit")
	s.IsStopped = func(context.Context) bool { return true }
	invoke(budgetTool, "user", env, 409, "APP_STOPPED")
	if calls != 2 {
		t.Fatal("unexpected engine calls", calls)
	}
}

func editQuote() map[string]any {
	return map[string]any{"tool": "photocraft.color_grade", "status": "free", "items": []any{}, "points": nil,
		"basis": map[string]any{"operation": "color_grade", "count": 1, "output_count": 3,
			"width": nil, "height": nil, "size_bytes": 123, "outputs": []any{"png", "psd", "comparison_ab"}},
		"reason": nil, "estimated_at": "2026-12-25T12:00:00Z"}
}

func TestBudgetFiltersEngineReceipts(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		want   string
	}{
		{"ok", 200, "output_count"}, {"text", 502, "INVALID_QUOTE"}, {"flat", 502, "INVALID_QUOTE"},
		{"top", 502, "INVALID_QUOTE"}, {"crop", 502, "INVALID_QUOTE"}, {"outputs", 502, "INVALID_QUOTE"},
		{"denied", 403, "PERMISSION_DENIED"}, {"invalid", 400, "arguments.crop_box"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				q := editQuote()
				b := q["basis"].(map[string]any)
				crop := map[string]any{"width": 20, "height": 10}
				b["crop"] = crop
				switch tc.name {
				case "denied", "invalid":
					code := "PERMISSION_DENIED"
					if tc.name == "invalid" {
						code = "invalid_argument"
					}
					failure := map[string]any{"code": code, "http_status": tc.status, "message": "private_marker",
						"details": map[string]any{"field": "arguments.crop_box", "token": "private_marker"}}
					json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"isError": true, "structuredContent": map[string]any{"error": failure}}})
					return
				case "top":
					q["platform_points"] = "private_marker"
				case "crop":
					crop["prompt"] = "private_marker"
				case "outputs":
					b["outputs"] = []any{"png", "psd", map[string]any{"token": "private_marker"}}
				}
				text, _ := json.Marshal(q)
				if tc.name == "text" {
					text = []byte(`{"prompt":"private_marker"}`)
				}
				result := cloneWithoutKeys(q)
				result["structuredContent"] = q
				result["content"] = []any{map[string]any{"type": "text", "text": string(text)}}
				if tc.name == "flat" {
					result["reason"] = "private_marker"
				}
				json.NewEncoder(w).Encode(map[string]any{"result": result})
			}))
			defer engine.Close()
			s := NewServer(PhotoCraftSpec())
			rec := httptest.NewRecorder()
			s.callAndWriteUpstreamTool(rec, httptest.NewRequest("POST", "/mcp", nil), 1, engine.URL, budgetTool,
				map[string]any{"tool": "photocraft.color_grade", "arguments": map[string]any{"crop_box": []int{0, 0, 20, 10}}})
			if calls != 1 || rec.Code != tc.status || !strings.Contains(rec.Body.String(), tc.want) || strings.Contains(rec.Body.String(), "private_marker") {
				t.Fatalf("calls=%d code=%d", calls, rec.Code)
			}
		})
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
