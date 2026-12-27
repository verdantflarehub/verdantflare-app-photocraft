package operatorcontrol

import (
	"net/http"
	"strings"
	"time"
)

const budgetTool = "photocraft.budget"

func budgetSpec(targets []ToolSpec) ToolSpec {
	names := make([]string, 0, len(targets))
	for _, t := range targets {
		names = append(names, t.Name)
	}
	required := []string{"tool", "arguments"}
	return ToolSpec{Name: budgetTool, Description: "Read-only estimate of a PhotoCraft operation without processing media or creating a task.",
		RequiredFields: required, InputSchema: map[string]any{"type": "object", "additionalProperties": false, "required": required,
			"properties": map[string]any{"tool": map[string]any{"type": "string", "enum": names}, "arguments": map[string]any{"type": "object"}}}}
}

func removedBudgetField[T any](args map[string]T) string {
	for _, key := range []string{"budget_limit", "budget_per_call", "total_budget", "budget_unit", "price_ceiling", "budget", "points", "platform_points", "quote_id", "approved", "approval", "approval_id", "budget_approved"} {
		if _, ok := args[key]; ok {
			return key
		}
	}
	return ""
}

func rejectBudgetFields(w http.ResponseWriter, id any, args map[string]any, prefix string) bool {
	if key := removedBudgetField(args); key != "" {
		writeMCPToolResult(w, 400, id, map[string]any{"error": map[string]any{"code": "unsupported_parameter", "details": map[string]any{"field": prefix + key}, "message": "Update the client and query photocraft.budget separately."}}, true)
		return true
	}
	return false
}

// Budget must run before the normal stopped/operation paths: both can
// change the queue. Only the engine's read-only method may be forwarded.
func (s *Server) handleBudget(w http.ResponseWriter, r *http.Request, id any, envelope map[string]any, user, org string) {
	invalid := func(field string) {
		writeMCPToolResult(w, 400, id, map[string]any{"error": map[string]any{"code": "invalid_argument", "details": map[string]any{"field": field}}}, true)
	}
	name, ok := envelope["tool"].(string)
	if !ok {
		invalid("tool")
		return
	}
	var target ToolSpec
	for _, spec := range s.Spec.EffectiveTools() {
		if spec.Name == name && name != budgetTool {
			target = spec
			break
		}
	}
	if target.Name == "" {
		writeMCPToolError(w, 404, id, "tool_not_found", "Unknown PhotoCraft operation")
		return
	}
	a, ok := envelope["arguments"].(map[string]any)
	if !ok || len(envelope) != 2 || embeddedMedia(a) {
		invalid("arguments")
		return
	}
	if rejectBudgetFields(w, id, a, "arguments.") {
		return
	}
	allowed, _ := target.InputSchema["properties"].(map[string]any)
	for key := range a {
		if _, ok := allowed[key]; !ok {
			invalid("arguments")
			return
		}
	}
	for _, key := range target.RequiredFields {
		if key == "idempotency_key" {
			continue
		}
		if key == "roi_box" {
			if validateROIBoxArg(a[key]) != nil {
				invalid("arguments.roi_box")
				return
			}
		} else if strings.TrimSpace(asString(a[key])) == "" {
			invalid("arguments." + key)
			return
		}
	}
	header := strings.TrimSpace(r.Header.Get("X-Project-Id"))
	if header != "" && header != asString(a["project_id"]) {
		invalid("arguments.project_id")
		return
	}
	if s.isStoppedNow(r.Context()) {
		writeMCPToolError(w, 409, id, "APP_STOPPED", "application is stopped")
		return
	}
	if name == "photocraft.operation.get" {
		op := strings.TrimSpace(asString(a["operation_id"]))
		rec, found, err := s.getTask(r.Context(), org, op)
		if err != nil {
			writeMCPToolError(w, 503, id, "DEPENDENCY_UNAVAILABLE", "Operation store unavailable")
			return
		}
		if found && rec.UserID == user {
			if s.ProjectACL != nil {
				if err := s.ProjectACL.VerifyBudgetSource(r.Context(), user, org, rec.ProjectID, asString(rec.Params["source_revision_id"]), asString(rec.Params["source_artifact_id"]), false); err != nil {
					writeMCPToolError(w, 403, id, "PERMISSION_DENIED", "Project access denied")
					return
				}
			}
			writeMCPToolResult(w, 200, id, map[string]any{"tool": name, "estimated_at": time.Now().UTC().Format(time.RFC3339Nano),
				"basis": map[string]any{"count": 1, "operation": "operation.get", "output_count": 0}, "status": "free", "items": []any{}, "reason": nil, "points": nil}, false)
			return
		}
		if found || !strings.HasPrefix(op, "op_") {
			writeMCPToolError(w, 404, id, "OPERATION_NOT_FOUND", "Operation not found")
			return
		}
	} else {
		for _, key := range []string{"source_artifact_id", "patch_artifact_id", "mask_artifact_id"} {
			if v, present := a[key]; present {
				if !fixedMediaID.MatchString(asString(v)) {
					invalid("arguments." + key)
					return
				}
				if s.ProjectACL != nil {
					err := s.ProjectACL.VerifyBudgetSource(r.Context(), user, org, asString(a["project_id"]), asString(a["source_revision_id"]), asString(v), name != "photocraft.document.inspect")
					if err != nil {
						status, code := ErrorCodeOf(err)
						writeMCPToolError(w, status, id, code, "Source unavailable")
						return
					}
				}
			}
		}
	}
	upstream := strings.TrimSpace(s.UpstreamMCPURL)
	if upstream == "" {
		writeMCPToolError(w, 503, id, "DEPENDENCY_UNAVAILABLE", "PhotoCraft metadata service unavailable")
		return
	}
	s.callAndWriteUpstreamTool(w, r, id, upstream, budgetTool, envelope)
}

func validLocalQuote(q map[string]any, target any) bool {
	items, ok := q["items"].([]any)
	basis, _ := q["basis"].(map[string]any)
	_, err := time.Parse(time.RFC3339Nano, asString(q["estimated_at"]))
	_, points := q["points"]
	_, reason := q["reason"]
	return ok && items != nil && len(items) == 0 && len(basis) > 0 && err == nil && q["tool"] == target && q["status"] == "free" && points && q["points"] == nil && reason && q["reason"] == nil
}
