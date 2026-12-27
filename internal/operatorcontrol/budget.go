package operatorcontrol

import "net/http"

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
		writeMCPToolResult(w, 400, id, map[string]any{"error": map[string]any{"code": "unsupported_parameter", "details": map[string]any{"field": prefix + key}, "message": "Update the client and query image.budget separately."}}, true)
		return true
	}
	return false
}
