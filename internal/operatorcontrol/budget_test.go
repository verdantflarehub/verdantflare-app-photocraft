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
		json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"structuredContent": map[string]any{"tool": "photocraft.color_grade", "status": "free", "items": []any{}, "points": nil, "basis": map[string]any{"output_count": 3}, "reason": nil, "estimated_at": "2026-12-25T12:00:00Z"}}})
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
	invoke(budgetTool, "user", env, 200, "output_count")
	invoke(budgetTool, "user", env, 502, "INVALID_QUOTE")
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
