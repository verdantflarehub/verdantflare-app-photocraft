// Package operatorcontrol implements the lightweight CPU-only Go control plane
// for VerdantFlare PhotoCraft (on-demand-job operator benchmark + 8 photocraft.* tools).
package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"
)

//go:embed dashboard.html
var embeddedDashboardHTML string

const maxLogBytes = 64 << 10
const maxEventsCount = 50

var (
	reBearer    = regexp.MustCompile(`(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+`)
	reSecretKV  = regexp.MustCompile(`(?i)((?:token|password|passwd|secret|cookie|set-cookie|api[_-]?key)\s*[:=]\s*)([^\s,;'"&]+)`)
	reSignedURL = regexp.MustCompile(`(?i)([?&](?:X-Amz-Signature|X-Amz-Credential|Signature|sig|token|access_token)=)[^&\s'"]+`)
)

func SanitizeAndCapLogs(raw string) string {
	s := reBearer.ReplaceAllString(raw, "${1}[REDACTED]")
	s = reSecretKV.ReplaceAllString(s, "${1}[REDACTED]")
	s = reSignedURL.ReplaceAllString(s, "${1}[REDACTED]")
	b := []byte(s)
	if len(b) > maxLogBytes {
		b = b[len(b)-maxLogBytes:]
	}
	return string(b)
}

type ToolSpec struct {
	Name           string
	Description    string
	InputSchema    map[string]any
	RequiredFields []string
}

type OperatorSpec struct {
	AppID       string
	AppVersion  string
	ServiceName string
	DisplayName string
	Subtitle    string
	GPUCount    int
	Tool        ToolSpec
	Tools       []ToolSpec
}

func (s OperatorSpec) EffectiveServiceName() string {
	if strings.TrimSpace(s.ServiceName) != "" {
		return strings.TrimSpace(s.ServiceName)
	}
	return strings.TrimSpace(s.AppID) + "-control"
}

func (s OperatorSpec) EffectiveTools() []ToolSpec {
	if len(s.Tools) > 0 {
		return s.Tools
	}
	if strings.TrimSpace(s.Tool.Name) != "" {
		return []ToolSpec{s.Tool}
	}
	return nil
}

type TaskRecord struct {
	TaskID         string         `json:"taskId"`
	AppID          string         `json:"appId"`
	Source         string         `json:"source"`
	UserID         string         `json:"userId"`
	OrganizationID string         `json:"organizationId"`
	ProjectID      string         `json:"projectId"`
	IdempotencyKey string         `json:"idempotencyKey,omitempty"`
	ParamsDigest   string         `json:"paramsDigest,omitempty"`
	Status         string         `json:"status"`
	Params         map[string]any `json:"params,omitempty"`
	Result         map[string]any `json:"result,omitempty"`
	CreatedAt      string         `json:"createdAt"`
	UpdatedAt      string         `json:"updatedAt"`
}

type RuntimeForwarder interface {
	Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error)
}

type Server struct {
	Spec             OperatorSpec
	AppVersion       string
	StudioToken      string
	Store            TaskStore
	Runtime          RuntimeForwarder
	IsStopped        func(ctx context.Context) bool
	UpstreamMCPURL   string
	UpstreamMCPToken string
	HTTPClient       *http.Client

	mu    sync.Mutex
	seq   int
	tasks []TaskRecord
}

func basePhotoCraftProps() map[string]any {
	return map[string]any{
		"project_id":         map[string]any{"type": "string"},
		"source_revision_id": map[string]any{"type": "string"},
		"source_file_id":     map[string]any{"type": "string"},
		"source_artifact_id": map[string]any{"type": "string"},
	}
}

func mergeProps(extra map[string]any) map[string]any {
	m := basePhotoCraftProps()
	for k, v := range extra {
		m[k] = v
	}
	return m
}

func PhotoCraftSpec() OperatorSpec {
	return OperatorSpec{
		AppID:       "photocraft",
		AppVersion:  "0.1.16",
		DisplayName: "PhotoCraft",
		Subtitle:    "非破坏性电影级人像精修、精准调色、特效伤妆、深度分层烟雾与分层 .psd 工程算子应用。",
		GPUCount:    0,
		Tools: []ToolSpec{
			{
				Name:           "photocraft.document.inspect",
				Description:    "Synchronously inspect a layered PSD/PSB document revision in a Project.",
				RequiredFields: []string{"project_id", "source_revision_id"},
				InputSchema: map[string]any{
					"type":       "object",
					"properties": basePhotoCraftProps(),
					"required":   []string{"project_id", "source_revision_id"},
				},
			},
			{
				Name:           "photocraft.operation.get",
				Description:    "Synchronously query an async PhotoCraft operation (5-state enum + queue metadata).",
				RequiredFields: []string{"operation_id"},
				InputSchema: map[string]any{
					"type":       "object",
					"properties": map[string]any{"operation_id": map[string]any{"type": "string"}},
					"required":   []string{"operation_id"},
				},
			},
			{
				Name:           "photocraft.portrait_retouch",
				Description:    "Non-destructive skin evening + real pores, bounded facial/body warp, and makeup highlights.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key": map[string]any{"type": "string"},
						"strength":        map[string]any{"type": "string", "enum": []string{"light", "medium"}},
						"add_pores":       map[string]any{"type": "boolean"},
						"control_points":  map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.color_grade",
				Description:    "Non-destructive selective color boost (e.g. greener greens with skin protection), .cube LUT, and shot matching.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":   map[string]any{"type": "string"},
						"greens_saturation": map[string]any{"type": "number"},
						"greens_lightness":  map[string]any{"type": "number"},
						"lut_preset":        map[string]any{"type": "string"},
						"lut_file":          map[string]any{"type": "string"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.apply_sfx_makeup",
				Description:    "Apply deterministic landmark-anchored scar/cut/blood SFX makeup layers offline.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":   map[string]any{"type": "string"},
						"asset_name":        map[string]any{"type": "string"},
						"anchor_region":     map[string]any{"type": "string", "enum": []string{"cheek", "hand_back", "forehead"}},
						"normalized_center": map[string]any{"type": "array"},
						"normalized_length": map[string]any{"type": "number"},
						"blend":             map[string]any{"type": "string"},
						"opacity":           map[string]any{"type": "number"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.add_atmosphere",
				Description:    "Depth-aware foreground/midground smoke or volumetric haze compositing with zero geometric drift.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":    map[string]any{"type": "string"},
						"midground_opacity":  map[string]any{"type": "number"},
						"foreground_opacity": map[string]any{"type": "number"},
						"tint_rgb":           map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.composite_patch",
				Description:    "Seamless feathered ROI patch compositing with strict outside_diff == 0.0 verification.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key", "roi_box"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":   map[string]any{"type": "string"},
						"patch_file_id":     map[string]any{"type": "string"},
						"patch_artifact_id": map[string]any{"type": "string"},
						"roi_box":           map[string]any{"type": "array"},
						"feather_px":        map[string]any{"type": "integer"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key", "roi_box"},
				},
			},
			{
				Name:           "photocraft.export_review",
				Description:    "Export flattened PNG and 100% pixel A/B comparison crop from an existing PSD revision.",
				RequiredFields: []string{"project_id", "source_revision_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key": map[string]any{"type": "string"},
						"crop_box":        map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "idempotency_key"},
				},
			},
		},
	}
}

func NewServer(spec OperatorSpec) *Server {
	return &Server{
		Spec:       spec,
		HTTPClient: &http.Client{Timeout: 60 * time.Second},
	}
}

func (s *Server) EffectiveAppVersion() string {
	if v := strings.TrimSpace(s.AppVersion); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("VF_APP_VERSION")); v != "" {
		return v
	}
	if v := strings.TrimSpace(s.Spec.AppVersion); v != "" {
		return v
	}
	return "0.1.16"
}

func (s *Server) InitStoreFromEnv(ctx context.Context) error {
	if s.Store != nil {
		return nil
	}
	pgStore, configured, err := OpenPostgresTaskStoreFromEnv(ctx, s.Spec.AppID, os.Getenv)
	if err != nil {
		return err
	}
	if configured && pgStore != nil {
		s.Store = pgStore
	}
	return nil
}

func (s *Server) Close() {
	if s != nil && s.Store != nil {
		s.Store.Close()
	}
}

func contextPlaceholder() context.Context { return context.Background() }
func withShortTimeout(d time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), d)
}

func (s *Server) renderDashboardHTML() string {
	normalized := strings.ReplaceAll(embeddedDashboardHTML, "\r\n", "\n")
	return strings.NewReplacer(
		"{{TITLE}}", s.Spec.DisplayName,
		"{{SUBTITLE}}", s.Spec.Subtitle,
		"{{APP_ID}}", s.Spec.AppID,
	).Replace(normalized)
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == "/healthz" {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "appId": s.Spec.AppID, "version": s.EffectiveAppVersion(), "gpuCount": 0})
		return
	}
	if r.URL.Path == StudioDeclarationPath || r.URL.Path == StudioAssetIndexPath || strings.HasPrefix(r.URL.Path, StudioAssetPathPrefix) {
		s.handleStudio(w, r)
		return
	}
	if r.Method == http.MethodGet && (r.URL.Path == "/" || r.URL.Path == "/dashboard") {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, s.renderDashboardHTML())
		return
	}
	if r.URL.Path == "/mcp" && r.Method == http.MethodPost {
		s.handleMCP(w, r)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/engine/") {
		s.handleEngine(w, r)
		return
	}
	if r.URL.Path == "/api/v1/tasks" || strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") {
		s.handleTasks(w, r)
		return
	}
	writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
}

func (s *Server) handleEngine(w http.ResponseWriter, r *http.Request) {
	if strings.TrimSpace(r.Header.Get("X-User-Id")) == "" || strings.TrimSpace(r.Header.Get("X-Organization-Id")) == "" {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	sub := strings.TrimPrefix(r.URL.Path, "/api/v1/engine/")
	querySub := sub
	if strings.HasPrefix(sub, "logs/") {
		container := strings.TrimPrefix(sub, "logs/")
		sub = "logs"
		querySub = "logs?container=" + container
	} else if r.URL.RawQuery != "" {
		querySub = sub + "?" + r.URL.RawQuery
	}
	if r.Method != http.MethodGet {
		if !strings.EqualFold(strings.TrimSpace(r.Header.Get("X-App-Manage")), "true") && !s.hasValidStudioBearer(r) {
			writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "app:manage required")
			return
		}
		if sub != "reclaim" && !(r.Method == http.MethodDelete && strings.HasPrefix(sub, "jobs/")) && s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
	}
	if s.Runtime == nil {
		writeErr(w, http.StatusServiceUnavailable, "RUNTIME_UNAVAILABLE", "runtime proxy not configured")
		return
	}
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(io.LimitReader(r.Body, 64<<10))
	}
	status, resp, err := s.Runtime.Forward(r.Context(), r.Method, querySub, body)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
		return
	}
	if r.Method == http.MethodGet && sub == "logs" {
		var doc map[string]any
		if json.Unmarshal(resp, &doc) == nil {
			if logs, ok := doc["logs"].(string); ok {
				doc["logs"] = SanitizeAndCapLogs(logs)
				resp, _ = json.Marshal(doc)
			}
		} else {
			resp, _ = json.Marshal(map[string]any{"logs": SanitizeAndCapLogs(string(resp))})
		}
	} else if r.Method == http.MethodGet && sub == "events" {
		var doc map[string]any
		if json.Unmarshal(resp, &doc) == nil {
			if items, ok := doc["items"].([]any); ok && len(items) > maxEventsCount {
				doc["items"] = items[:maxEventsCount]
				resp, _ = json.Marshal(doc)
			}
		}
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(resp)
}

func (s *Server) handleTasks(w http.ResponseWriter, r *http.Request) {
	userID := strings.TrimSpace(r.Header.Get("X-User-Id"))
	orgID := strings.TrimSpace(r.Header.Get("X-Organization-Id"))
	projectID := strings.TrimSpace(r.Header.Get("X-Project-Id"))
	if userID == "" || orgID == "" {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodGet {
		items, err := s.listTasks(r.Context(), orgID, projectID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"items": items})
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodPost {
		if s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
		var req struct {
			ProjectID      string         `json:"projectId"`
			IdempotencyKey string         `json:"idempotencyKey"`
			Params         map[string]any `json:"params"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "invalid task payload")
			return
		}
		if projectID == "" {
			projectID = strings.TrimSpace(req.ProjectID)
		}
		rec, replayed, err := s.submitTask(r.Context(), "ui", userID, orgID, projectID, strings.TrimSpace(req.IdempotencyKey), req.Params)
		if err != nil {
			if errors.Is(err, ErrIdempotencyConflict) {
				writeErr(w, http.StatusConflict, "IDEMPOTENCY_CONFLICT", err.Error())
				return
			}
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		code := http.StatusCreated
		if replayed {
			code = http.StatusOK
		}
		writeJSON(w, code, rec)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") && r.Method == http.MethodGet {
		taskID := strings.TrimPrefix(r.URL.Path, "/api/v1/tasks/")
		rec, ok, err := s.getTask(r.Context(), orgID, taskID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		if !ok {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
			return
		}
		writeJSON(w, http.StatusOK, rec)
		return
	}
	writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
}

func (s *Server) handleMCP(w http.ResponseWriter, r *http.Request) {
	rawBody, err := io.ReadAll(io.LimitReader(r.Body, 256<<10))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": nil, "error": map[string]any{"code": -32700, "message": "invalid json"}})
		return
	}
	var rpc struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      any             `json:"id"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params"`
	}
	if err := json.Unmarshal(rawBody, &rpc); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": nil, "error": map[string]any{"code": -32700, "message": "invalid json"}})
		return
	}
	tools := s.Spec.EffectiveTools()
	switch rpc.Method {
	case "initialize":
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": s.Spec.EffectiveServiceName(), "version": s.EffectiveAppVersion()},
			},
		})
	case "tools/list":
		list := make([]map[string]any, 0, len(tools))
		for _, t := range tools {
			list = append(list, map[string]any{
				"name":        t.Name,
				"description": t.Description,
				"inputSchema": t.InputSchema,
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "result": map[string]any{"tools": list}})
	case "tools/call":
		userID := strings.TrimSpace(r.Header.Get("X-User-Id"))
		orgID := strings.TrimSpace(r.Header.Get("X-Organization-Id"))
		if userID == "" || orgID == "" {
			writeJSON(w, http.StatusForbidden, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32001, "message": "PERMISSION_DENIED"}})
			return
		}
		if s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeJSON(w, http.StatusConflict, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32002, "message": "APP_STOPPED"}})
			return
		}
		var call struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(rpc.Params, &call); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "unknown tool"}})
			return
		}
		var matched *ToolSpec
		for i := range tools {
			if tools[i].Name == call.Name {
				matched = &tools[i]
				break
			}
		}
		if matched == nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "unknown tool"}})
			return
		}
		for _, reqField := range matched.RequiredFields {
			v, ok := call.Arguments[reqField]
			if !ok || v == nil {
				writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32602, "message": reqField + " is required"}})
				return
			}
			if str, isStr := v.(string); isStr && strings.TrimSpace(str) == "" {
				writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32602, "message": reqField + " is required"}})
				return
			}
		}

		// If upstream Python PhotoCraft engine URL is configured, record async ledger entry and delegate execution.
		if upstream := strings.TrimSpace(s.UpstreamMCPURL); upstream != "" {
			if call.Name != "photocraft.operation.get" && call.Name != "photocraft.document.inspect" {
				projectID, _ := call.Arguments["project_id"].(string)
				idemKey, _ := call.Arguments["idempotency_key"].(string)
				params := cloneWithoutKeys(call.Arguments, "idempotency_key")
				params["tool"] = call.Name
				_, _, _ = s.submitTask(r.Context(), "mcp", userID, orgID, strings.TrimSpace(projectID), strings.TrimSpace(idemKey), params)
			}
			s.forwardUpstreamMCP(w, r, upstream, rawBody)
			return
		}

		if call.Name == "photocraft.operation.get" {
			opID, _ := call.Arguments["operation_id"].(string)
			rec, ok, err := s.getTask(r.Context(), orgID, strings.TrimSpace(opID))
			if err != nil {
				writeJSON(w, http.StatusInternalServerError, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32603, "message": err.Error()}})
				return
			}
			if !ok {
				writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32004, "message": "OPERATION_NOT_FOUND"}})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"jsonrpc": "2.0",
				"id":      rpc.ID,
				"result": map[string]any{
					"operation_id": rec.TaskID,
					"task_id":      rec.TaskID,
					"state":        rec.Status,
					"status":       rec.Status,
					"project_id":   rec.ProjectID,
					"created_at":   rec.CreatedAt,
				},
			})
			return
		}
		if call.Name == "photocraft.document.inspect" {
			projectID, _ := call.Arguments["project_id"].(string)
			revID, _ := call.Arguments["source_revision_id"].(string)
			writeJSON(w, http.StatusOK, map[string]any{
				"jsonrpc": "2.0",
				"id":      rpc.ID,
				"result": map[string]any{
					"project_id":         projectID,
					"source_revision_id": revID,
					"operator_app_id":    s.Spec.AppID,
					"layers":             []any{},
				},
			})
			return
		}

		projectID, _ := call.Arguments["project_id"].(string)
		idemKey, _ := call.Arguments["idempotency_key"].(string)
		params := cloneWithoutKeys(call.Arguments, "idempotency_key")
		params["tool"] = call.Name
		rec, _, err := s.submitTask(r.Context(), "mcp", userID, orgID, strings.TrimSpace(projectID), strings.TrimSpace(idemKey), params)
		if err != nil {
			if errors.Is(err, ErrIdempotencyConflict) {
				writeJSON(w, http.StatusConflict, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32009, "message": "IDEMPOTENCY_CONFLICT"}})
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32603, "message": err.Error()}})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"operation_id":    rec.TaskID,
				"task_id":         rec.TaskID,
				"idempotency_key": rec.IdempotencyKey,
				"state":           "running",
				"status":          rec.Status,
				"operator_app_id": s.Spec.AppID,
				"tool":            call.Name,
				"created_at":      rec.CreatedAt,
			},
		})
	default:
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "method not found"}})
	}
}

func (s *Server) forwardUpstreamMCP(w http.ResponseWriter, r *http.Request, upstream string, rawBody []byte) {
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, upstream, bytes.NewReader(rawBody))
	if err != nil {
		writeErr(w, http.StatusBadGateway, "UPSTREAM_INVALID", err.Error())
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-User-Id", r.Header.Get("X-User-Id"))
	req.Header.Set("X-Organization-Id", r.Header.Get("X-Organization-Id"))
	if reqID := r.Header.Get("X-Request-Id"); reqID != "" {
		req.Header.Set("X-Request-Id", reqID)
	}
	if tok := strings.TrimSpace(s.UpstreamMCPToken); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	} else if auth := r.Header.Get("Authorization"); auth != "" {
		req.Header.Set("Authorization", auth)
	}
	cli := s.HTTPClient
	if cli == nil {
		cli = &http.Client{Timeout: 60 * time.Second}
	}
	resp, err := cli.Do(req)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "UPSTREAM_UNAVAILABLE", err.Error())
		return
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(out)
}

func (s *Server) submitTask(ctx context.Context, source, userID, orgID, projectID, idemKey string, params map[string]any) (TaskRecord, bool, error) {
	digest := computeDigest(params)
	buildRecord := func(seq int64) TaskRecord {
		now := time.Now().UTC().Format(time.RFC3339)
		return TaskRecord{
			TaskID:         s.Spec.AppID + "-" + time.Now().UTC().Format("20060102150405") + "-" + string(rune('a'+int(seq%26))),
			AppID:          s.Spec.AppID,
			Source:         source,
			UserID:         userID,
			OrganizationID: orgID,
			ProjectID:      projectID,
			IdempotencyKey: idemKey,
			ParamsDigest:   digest,
			Status:         "queued",
			Params:         params,
			CreatedAt:      now,
			UpdatedAt:      now,
		}
	}
	if s.Store != nil {
		return s.Store.CreateOrReplay(ctx, buildRecord, orgID, projectID, idemKey, digest)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if idemKey != "" {
		for _, t := range s.tasks {
			if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == idemKey {
				if t.ParamsDigest != digest {
					return TaskRecord{}, false, ErrIdempotencyConflict
				}
				return t, true, nil
			}
		}
	}
	s.seq++
	rec := buildRecord(int64(s.seq))
	s.tasks = append(s.tasks, rec)
	return rec, false, nil
}

func (s *Server) listTasks(ctx context.Context, orgID, projectID string) ([]TaskRecord, error) {
	if s.Store != nil {
		return s.Store.List(ctx, orgID, projectID)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]TaskRecord, 0)
	for i := len(s.tasks) - 1; i >= 0; i-- {
		t := s.tasks[i]
		if t.OrganizationID != orgID {
			continue
		}
		if projectID != "" && t.ProjectID != projectID {
			continue
		}
		out = append(out, t)
	}
	return out, nil
}

func (s *Server) getTask(ctx context.Context, orgID, taskID string) (TaskRecord, bool, error) {
	if s.Store != nil {
		return s.Store.Get(ctx, orgID, taskID)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, t := range s.tasks {
		if t.OrganizationID == orgID && t.TaskID == taskID {
			return t, true, nil
		}
	}
	return TaskRecord{}, false, nil
}

type HTTPRuntimeForwarder struct {
	BaseURL   string
	AppID     string
	TokenPath string
	Client    *http.Client
}

func NewDefaultRuntimeForwarder(appID string) *HTTPRuntimeForwarder {
	tokenPath := os.Getenv("OPERATOR_ENGINE_TOKEN_PATH")
	if tokenPath == "" {
		tokenPath = "/var/run/secrets/verdantflare/operator-engine/token"
	}
	return &HTTPRuntimeForwarder{
		BaseURL:   os.Getenv("STATION_RUNTIME_URL"),
		AppID:     appID,
		TokenPath: tokenPath,
		Client:    &http.Client{Timeout: 15 * time.Second},
	}
}

func (f *HTTPRuntimeForwarder) Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error) {
	rawTok, err := os.ReadFile(f.TokenPath)
	if err != nil {
		return 0, nil, errors.New("projected sa token unavailable")
	}
	url := strings.TrimRight(f.BaseURL, "/") + "/internal/v1/operator-engine/" + f.AppID + "/" + strings.TrimLeft(subPath, "/")
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(rawTok)))
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	client := f.Client
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, out, err
}

func cloneWithoutKeys(in map[string]any, drop ...string) map[string]any {
	skip := make(map[string]bool, len(drop))
	for _, k := range drop {
		skip[k] = true
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		if !skip[k] {
			out[k] = v
		}
	}
	return out
}

func computeDigest(params map[string]any) string {
	if len(params) == 0 {
		return "empty"
	}
	b, _ := json.Marshal(params)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"code": code, "errorCode": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
