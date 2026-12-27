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
	TaskID           string         `json:"taskId"`
	AppID            string         `json:"appId"`
	Source           string         `json:"source"`
	UserID           string         `json:"userId"`
	OrganizationID   string         `json:"organizationId"`
	ProjectID        string         `json:"projectId"`
	IdempotencyKey   string         `json:"idempotencyKey,omitempty"`
	ParamsDigest     string         `json:"paramsDigest,omitempty"`
	Status           string         `json:"status"`
	Params           map[string]any `json:"params,omitempty"`
	Result           map[string]any `json:"result,omitempty"`
	InputPreviewURL  string         `json:"inputPreviewUrl,omitempty"`
	OutputPreviewURL string         `json:"outputPreviewUrl,omitempty"`
	CreatedAt        string         `json:"createdAt"`
	UpdatedAt        string         `json:"updatedAt"`
}

type RuntimeForwarder interface {
	Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error)
}

type Server struct {
	Spec              OperatorSpec
	AppVersion        string
	StudioToken       string
	Store             TaskStore
	Runtime           RuntimeForwarder
	ProjectACL        ProjectVerifier
	IsStopped         func(ctx context.Context) bool
	UpstreamMCPURL    string
	UpstreamMCPToken  string
	JobTemplateImage  string
	JobTemplateDigest string
	WorkerInterval    time.Duration
	HTTPClient        *http.Client

	mu         sync.Mutex
	schedMu    sync.Mutex
	workerOnce sync.Once
	wakeCh     chan struct{}
	seq        int
	tasks      []TaskRecord
}

var fixedMediaID = regexp.MustCompile("^vfa1_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")

func embeddedMedia(value any) bool {
	switch v := value.(type) {
	case map[string]any:
		for k, x := range v {
			switch k {
			case "content_ref", "base64", "image_base64", "bytes", "data_url", "source_file_id", "patch_file_id":
				return true
			}
			if embeddedMedia(x) {
				return true
			}
		}
	case []any:
		for _, x := range v {
			if embeddedMedia(x) {
				return true
			}
		}
	case string:
		return len(v) > 1024 || strings.HasPrefix(strings.ToLower(v), "data:")
	}
	return false
}

func mediaSchema() map[string]any {
	return map[string]any{"type": "string", "pattern": fixedMediaID.String()}
}

func basePhotoCraftProps() map[string]any {
	return map[string]any{
		"project_id":         map[string]any{"type": "string"},
		"source_revision_id": map[string]any{"type": "string"},
		"source_artifact_id": mediaSchema(),
	}
}

func mergeProps(extra map[string]any) map[string]any {
	m := basePhotoCraftProps()
	m["timeout_seconds"] = map[string]any{"type": "integer"}
	m["crop_box"] = map[string]any{"type": "array"}
	if extra["lut_preset"] != nil {
		for _, k := range []string{"lut_opacity", "grain_amount"} {
			m[k] = map[string]any{"type": "number"}
		}
		m["grain_seed"] = map[string]any{"type": "integer"}
		for _, k := range []string{"color_balance", "curves"} {
			m[k] = map[string]any{"type": "object"}
		}
	}
	if extra["strength"] != nil {
		m["highlights"] = map[string]any{"type": "boolean"}
		m["highlight_intensity"] = map[string]any{"type": "number"}
	}
	if extra["anchor_region"] != nil {
		m["angle_deg"] = map[string]any{"type": "number"}
	}
	for k, v := range extra {
		m[k] = v
	}
	return m
}

func PhotoCraftSpec() OperatorSpec {
	spec := OperatorSpec{
		AppID:       "photocraft",
		AppVersion:  "0.2.10",
		DisplayName: "PhotoCraft",
		Subtitle:    "非破坏性电影级人像精修、精准调色、特效伤妆、深度分层烟雾与分层 .psd 工程算子应用。",
		GPUCount:    0,
		Tools: []ToolSpec{
			{
				Name:           "photocraft.document.inspect",
				Description:    "Synchronously inspect a layered PSD/PSB document revision in a Project.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id"},
				InputSchema: map[string]any{
					"type":       "object",
					"properties": basePhotoCraftProps(),
					"required":   []string{"project_id", "source_revision_id", "source_artifact_id"},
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
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key": map[string]any{"type": "string"},
						"strength":        map[string]any{"type": "string", "enum": []string{"none", "light", "medium"}},
						"add_pores":       map[string]any{"type": "boolean"},
						"control_points":  map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.color_grade",
				Description:    "Non-destructive selective color boost (e.g. greener greens with skin protection), .cube LUT, and shot matching.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":   map[string]any{"type": "string"},
						"greens_saturation": map[string]any{"type": "number"},
						"greens_lightness":  map[string]any{"type": "number"},
						"lut_preset":        map[string]any{"type": "string"},
						"lut_file":          map[string]any{"type": "string"},
					}),
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.apply_sfx_makeup",
				Description:    "Apply deterministic landmark-anchored scar/cut/blood SFX makeup layers offline.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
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
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.add_atmosphere",
				Description:    "Depth-aware foreground/midground smoke or volumetric haze compositing with zero geometric drift.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":    map[string]any{"type": "string"},
						"midground_opacity":  map[string]any{"type": "number"},
						"foreground_opacity": map[string]any{"type": "number"},
						"tint_rgb":           map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				},
			},
			{
				Name:           "photocraft.composite_patch",
				Description:    "Seamless feathered ROI patch compositing with strict outside_diff == 0.0 verification.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key", "roi_box", "patch_artifact_id"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key":   map[string]any{"type": "string"},
						"mask_artifact_id":  mediaSchema(),
						"patch_artifact_id": mediaSchema(),
						"roi_box":           map[string]any{"type": "array"},
						"feather_px":        map[string]any{"type": "integer"},
					}),
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key", "roi_box", "patch_artifact_id"},
				},
			},
			{
				Name:           "photocraft.export_review",
				Description:    "Export flattened PNG and 100% pixel A/B comparison crop from an existing PSD revision.",
				RequiredFields: []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				InputSchema: map[string]any{
					"type": "object",
					"properties": mergeProps(map[string]any{
						"idempotency_key": map[string]any{"type": "string"},
						"crop_box":        map[string]any{"type": "array"},
					}),
					"required": []string{"project_id", "source_revision_id", "source_artifact_id", "idempotency_key"},
				},
			},
		},
	}
	spec.Tools = append(spec.Tools, budgetSpec(spec.Tools))
	return spec
}

func NewServer(spec OperatorSpec) *Server {
	return &Server{
		Spec:           spec,
		WorkerInterval: 900 * time.Millisecond,
		HTTPClient:     &http.Client{Timeout: 60 * time.Second},
		wakeCh:         make(chan struct{}, 1),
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
	return "0.2.10"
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
		if sub != "reclaim" && !(r.Method == http.MethodDelete && strings.HasPrefix(sub, "jobs/")) && s.isStoppedNow(r.Context()) {
			s.FailQueuedTasks(r.Context(), "APP_STOPPED", "application is stopped")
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
	if r.Method == http.MethodPost && sub == "jobs" && len(body) > 0 {
		var jobDoc map[string]any
		if json.Unmarshal(body, &jobDoc) == nil {
			if _, ok := jobDoc["taskId"]; !ok || strings.TrimSpace(asString(jobDoc["taskId"])) == "" {
				jobDoc["taskId"] = "warmup-" + time.Now().UTC().Format("20060102150405")
			}
			if _, ok := jobDoc["templateDigest"]; !ok || strings.TrimSpace(asString(jobDoc["templateDigest"])) == "" {
				if asString(jobDoc["template"]) == "" || asString(jobDoc["template"]) == "retouch" {
					jobDoc["template"] = "retouch"
					jobDoc["templateDigest"] = s.effectiveJobTemplateDigest()
				}
			}
			if enriched, mErr := json.Marshal(jobDoc); mErr == nil {
				body = enriched
			}
		}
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
		if s.hasExecutionBackend() {
			s.StepQueue(r.Context())
		}
		items, err := s.listTasks(r.Context(), orgID, projectID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		visible := items[:0]
		for _, item := range items {
			if item.UserID != userID {
				continue
			}
			projectTaskReceipt(&item)
			visible = append(visible, item)
		}
		items = visible
		writeJSON(w, http.StatusOK, map[string]any{"items": items})
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodPost {
		var req struct {
			ProjectID        string         `json:"projectId"`
			IdempotencyKey   string         `json:"idempotencyKey"`
			SourceArtifactID string         `json:"sourceArtifactId"`
			Params           map[string]any `json:"params"`
		}
		raw, err := io.ReadAll(io.LimitReader(r.Body, (64<<10)+1))
		var fields map[string]json.RawMessage
		if err != nil || len(raw) > 64<<10 || json.Unmarshal(raw, &fields) != nil || fields == nil || json.Unmarshal(raw, &req) != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "invalid task payload")
			return
		}
		field := removedBudgetField(fields)
		if key := removedBudgetField(req.Params); field == "" && key != "" {
			field = "params." + key
		}
		if field != "" {
			const code = "unsupported_parameter"
			writeJSON(w, 400, map[string]any{"code": code, "errorCode": code, "error_code": code, "details": map[string]any{"field": field}, "message": "Query photocraft.budget separately."})
			return
		}
		if s.isStoppedNow(r.Context()) {
			s.FailQueuedTasks(r.Context(), "APP_STOPPED", "application is stopped")
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
		if req.Params == nil {
			req.Params = map[string]any{}
		}
		if reqProj := strings.TrimSpace(req.ProjectID); reqProj != "" {
			if projectID != "" && projectID != reqProj {
				writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "project_scope_mismatch")
				return
			}
			projectID = reqProj
		}
		if embeddedMedia(req.Params) {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "fixed artifact IDs required")
			return
		}
		if projectID == "" {
			projectID = strings.TrimSpace(asString(req.Params["project_id"]))
		}
		srcRev := strings.TrimSpace(asString(req.Params["source_revision_id"]))
		srcFile := strings.TrimSpace(asString(req.Params["source_file_id"]))
		srcArt := firstNonEmpty(
			strings.TrimSpace(req.SourceArtifactID),
			strings.TrimSpace(asString(req.Params["source_artifact_id"])),
			strings.TrimSpace(asString(req.Params["input_artifact"])),
		)
		resolvedRev, resolvedArt, aclErr := s.verifyAdmission(r.Context(), userID, orgID, projectID, srcRev, srcFile, srcArt, s.ProjectACL != nil)
		if aclErr != nil {
			st, code := ErrorCodeOf(aclErr)
			writeErr(w, st, code, aclErr.Error())
			return
		}
		for _, key := range []string{"source_artifact_id", "input_artifact"} {
			if value, ok := req.Params[key]; ok && asString(value) != resolvedArt {
				writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "ambiguous source")
				return
			}
		}
		params := cloneWithoutKeys(req.Params, "input_artifact")
		if resolvedRev != "" && asString(params["source_revision_id"]) == "" {
			params["source_revision_id"] = resolvedRev
		}
		if resolvedArt != "" && asString(params["source_artifact_id"]) == "" {
			params["source_artifact_id"] = resolvedArt
		}
		rec, replayed, err := s.submitTask(r.Context(), "ui", userID, orgID, projectID, strings.TrimSpace(req.IdempotencyKey), params)
		if err != nil {
			st, code := ErrorCodeOf(err)
			writeErr(w, st, code, err.Error())
			return
		}
		if !replayed && s.hasExecutionBackend() {
			s.StepQueue(r.Context())
			s.NotifyWorker()
			if updated, ok, gErr := s.getTask(r.Context(), orgID, rec.TaskID); gErr == nil && ok {
				rec = updated
			}
		}
		projectTaskReceipt(&rec)
		code := http.StatusCreated
		if replayed {
			code = http.StatusOK
		}
		writeJSON(w, code, rec)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") && r.Method == http.MethodGet {
		if s.hasExecutionBackend() {
			s.StepQueue(r.Context())
		}
		taskID := strings.TrimPrefix(r.URL.Path, "/api/v1/tasks/")
		rec, ok, err := s.getTask(r.Context(), orgID, taskID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		if !ok || rec.UserID != userID {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
			return
		}
		projectTaskReceipt(&rec)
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
			writeMCPToolError(w, http.StatusForbidden, rpc.ID, "PERMISSION_DENIED", "PERMISSION_DENIED")
			return
		}
		var call struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(rpc.Params, &call); err != nil {
			writeMCPToolError(w, http.StatusNotFound, rpc.ID, "TOOL_NOT_FOUND", "unknown tool")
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
			writeMCPToolError(w, http.StatusNotFound, rpc.ID, "TOOL_NOT_FOUND", "unknown tool")
			return
		}
		if rejectBudgetFields(w, rpc.ID, call.Arguments, "") {
			return
		}
		if call.Name == budgetTool {
			s.handleBudget(w, r, rpc.ID, call.Arguments, userID, orgID)
			return
		}
		if s.isStoppedNow(r.Context()) {
			s.FailQueuedTasks(r.Context(), "APP_STOPPED", "application is stopped")
			if call.Name != "photocraft.operation.get" {
				writeMCPToolError(w, http.StatusConflict, rpc.ID, "APP_STOPPED", "application is stopped")
				return
			}
		}
		if embeddedMedia(call.Arguments) {
			writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "fixed artifact IDs required")
			return
		}
		allowed, _ := matched.InputSchema["properties"].(map[string]any)
		for field := range call.Arguments {
			if _, ok := allowed[field]; !ok {
				writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "unknown argument")
				return
			}
		}
		for _, reqField := range matched.RequiredFields {
			v, ok := call.Arguments[reqField]
			if !ok || v == nil {
				writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", reqField+" is required")
				return
			}
			if str, isStr := v.(string); isStr && strings.TrimSpace(str) == "" {
				writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", reqField+" is required")
				return
			}
		}

		if call.Name == "photocraft.operation.get" {
			if s.hasExecutionBackend() {
				s.StepQueue(r.Context())
			}
			opID := strings.TrimSpace(asString(call.Arguments["operation_id"]))
			rec, ok, err := s.getTask(r.Context(), orgID, opID)
			if err != nil {
				writeMCPToolError(w, http.StatusInternalServerError, rpc.ID, "INTERNAL_ERROR", err.Error())
				return
			}
			if ok && rec.UserID == userID {
				if s.ProjectACL != nil {
					_, _, err := s.verifyAdmission(r.Context(), userID, orgID, rec.ProjectID, asString(rec.Params["source_revision_id"]), "", asString(rec.Params["source_artifact_id"]), true)
					if err != nil {
						writeMCPToolError(w, http.StatusForbidden, rpc.ID, "PERMISSION_DENIED", "project access denied")
						return
					}
				}
				projectTaskReceipt(&rec)
				payload := buildOperationGetPayload(rec)
				writeMCPToolResult(w, http.StatusOK, rpc.ID, payload, false)
				return
			}
			if upstream := strings.TrimSpace(s.UpstreamMCPURL); upstream != "" && strings.HasPrefix(opID, "op_") {
				s.callAndWriteUpstreamTool(w, r, rpc.ID, upstream, call.Name, call.Arguments)
				return
			}
			writeMCPToolError(w, http.StatusNotFound, rpc.ID, "OPERATION_NOT_FOUND", "OPERATION_NOT_FOUND")
			return
		}

		projectID := strings.TrimSpace(asString(call.Arguments["project_id"]))
		if hdrProj := strings.TrimSpace(r.Header.Get("X-Project-Id")); hdrProj != "" && projectID != "" && hdrProj != projectID {
			writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "project_scope_mismatch")
			return
		}
		revID := strings.TrimSpace(asString(call.Arguments["source_revision_id"]))
		srcFile := strings.TrimSpace(asString(call.Arguments["source_file_id"]))
		srcArt := strings.TrimSpace(asString(call.Arguments["source_artifact_id"]))
		if call.Name == "photocraft.composite_patch" {
			if err := validateROIBoxArg(call.Arguments["roi_box"]); err != nil {
				st, code := ErrorCodeOf(err)
				writeMCPToolError(w, st, rpc.ID, code, err.Error())
				return
			}
		}
		resolvedRev, resolvedArt, aclErr := s.verifyAdmission(r.Context(), userID, orgID, projectID, revID, srcFile, srcArt, true)
		if aclErr != nil {
			st, code := ErrorCodeOf(aclErr)
			writeMCPToolError(w, st, rpc.ID, code, aclErr.Error())
			return
		}

		for _, key := range []string{"patch_artifact_id", "mask_artifact_id"} {
			if value, ok := call.Arguments[key]; ok {
				if _, _, err := s.verifyAdmission(r.Context(), userID, orgID, projectID, resolvedRev, "", asString(value), true); err != nil {
					st, code := ErrorCodeOf(err)
					writeMCPToolError(w, st, rpc.ID, code, err.Error())
					return
				}
			}
		}
		if call.Name == "photocraft.document.inspect" {
			if upstream := strings.TrimSpace(s.UpstreamMCPURL); upstream != "" {
				s.callAndWriteUpstreamTool(w, r, rpc.ID, upstream, call.Name, call.Arguments)
				return
			}
			writeMCPToolResult(w, http.StatusOK, rpc.ID, map[string]any{
				"project_id":         projectID,
				"source_revision_id": revID,
				"operator_app_id":    s.Spec.AppID,
				"layers":             []any{},
			}, false)
			return
		}

		idemKey := strings.TrimSpace(asString(call.Arguments["idempotency_key"]))
		params := cloneWithoutKeys(call.Arguments, "idempotency_key")
		params["tool"] = call.Name
		if resolvedRev != "" && asString(params["source_revision_id"]) == "" {
			params["source_revision_id"] = resolvedRev
		}
		if resolvedArt != "" && asString(params["source_artifact_id"]) == "" {
			params["resolved_artifact_id"] = resolvedArt
		}
		rec, replayed, err := s.submitTask(r.Context(), "mcp", userID, orgID, projectID, idemKey, params)
		if err != nil {
			st, code := ErrorCodeOf(err)
			writeMCPToolError(w, st, rpc.ID, code, err.Error())
			return
		}
		if !replayed && s.hasExecutionBackend() {
			s.StepQueue(r.Context())
			s.NotifyWorker()
			if updated, ok, gErr := s.getTask(r.Context(), orgID, rec.TaskID); gErr == nil && ok {
				rec = updated
			}
		}
		writeMCPToolResult(w, http.StatusOK, rpc.ID, map[string]any{
			"operation_id":    rec.TaskID,
			"task_id":         rec.TaskID,
			"idempotency_key": rec.IdempotencyKey,
			"state":           mapTaskStatusToOpState(rec.Status),
			"status":          rec.Status,
			"operator_app_id": s.Spec.AppID,
			"tool":            call.Name,
			"project_id":      rec.ProjectID,
			"created_at":      rec.CreatedAt,
		}, false)
	default:
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "method not found"}})
	}
}

func (s *Server) callAndWriteUpstreamTool(w http.ResponseWriter, r *http.Request, rpcID any, upstream, toolName string, arguments map[string]any) {
	payload, isErr, status, err := s.callUpstreamTool(r.Context(), upstream, r.Header.Get("X-User-Id"), r.Header.Get("X-Organization-Id"), r.Header.Get("X-Request-Id"), toolName, arguments)
	if toolName == budgetTool {
		switch {
		case err != nil:
			writeMCPToolError(w, 502, rpcID, "UPSTREAM_UNAVAILABLE", "PhotoCraft metadata service unavailable")
		case isErr:
			writeBudgetFailure(w, rpcID, status, payload, arguments)
		case status != http.StatusOK || !validLocalQuote(payload, arguments["tool"]):
			writeMCPToolError(w, 502, rpcID, "INVALID_QUOTE", "Invalid PhotoCraft quote")
		default:
			writeMCPToolResult(w, 200, rpcID, payload, false)
		}
		return
	}
	if err != nil {
		writeMCPToolError(w, http.StatusBadGateway, rpcID, "UPSTREAM_UNAVAILABLE", err.Error())
		return
	}
	if isErr {
		if status < 400 {
			status = http.StatusBadRequest
			if errObj, ok := payload["error"].(map[string]any); ok {
				if hs, ok := errObj["http_status"].(float64); ok && hs >= 400 {
					status = int(hs)
				}
			}
		}
		writeMCPToolResult(w, status, rpcID, payload, true)
		return
	}
	writeMCPToolResult(w, http.StatusOK, rpcID, payload, false)
}

func (s *Server) callUpstreamTool(ctx context.Context, upstream, userID, orgID, reqID, toolName string, arguments map[string]any) (map[string]any, bool, int, error) {
	if reqID == "" {
		reqID = newUUIDv7()
	}
	rpcBody, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      reqID,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      toolName,
			"arguments": arguments,
		},
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstream, bytes.NewReader(rpcBody))
	if err != nil {
		return nil, false, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-User-Id", userID)
	req.Header.Set("X-Organization-Id", orgID)
	req.Header.Set("X-Request-Id", reqID)
	if tok := strings.TrimSpace(s.UpstreamMCPToken); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	cli := s.HTTPClient
	if cli == nil {
		cli = &http.Client{Timeout: 60 * time.Second}
	}
	resp, err := cli.Do(req)
	if err != nil {
		return nil, false, 0, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	var env struct {
		Result map[string]any `json:"result"`
		Error  map[string]any `json:"error"`
	}
	if json.Unmarshal(raw, &env) != nil {
		return nil, true, resp.StatusCode, errors.New("invalid upstream mcp json")
	}
	if env.Error != nil {
		return map[string]any{"error": env.Error}, true, resp.StatusCode, nil
	}
	if env.Result == nil {
		return map[string]any{}, resp.StatusCode >= 400, resp.StatusCode, nil
	}
	isErr, _ := env.Result["isError"].(bool)
	if toolName == budgetTool && !isErr {
		sc, _ := env.Result["structuredContent"].(map[string]any)
		if len(sc) == 0 || !matchingBudgetContent(env.Result, sc) {
			return nil, false, http.StatusBadGateway, nil
		}
	}
	if sc, ok := env.Result["structuredContent"].(map[string]any); ok && len(sc) > 0 {
		return sc, isErr, resp.StatusCode, nil
	}
	cleaned := cloneWithoutKeys(env.Result, "content", "structuredContent", "isError")
	return cleaned, isErr, resp.StatusCode, nil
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
		rec, replay, err := s.Store.CreateOrReplay(ctx, buildRecord, orgID, projectID, idemKey, digest)
		if err == nil && replay && rec.UserID != userID {
			return TaskRecord{}, false, ErrPermissionDenied
		}
		return rec, replay, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if idemKey != "" {
		for _, t := range s.tasks {
			if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == idemKey {
				if t.UserID != userID {
					return TaskRecord{}, false, ErrPermissionDenied
				}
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

func (s *Server) listActiveTasks(ctx context.Context) ([]TaskRecord, error) {
	if s.Store != nil {
		return s.Store.ListActive(ctx)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]TaskRecord, 0)
	for _, t := range s.tasks {
		if t.Status == "queued" || t.Status == "running" {
			out = append(out, t)
		}
	}
	return out, nil
}

func (s *Server) updateTask(ctx context.Context, rec TaskRecord) error {
	rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if s.Store != nil {
		return s.Store.Update(ctx, rec)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.tasks {
		if s.tasks[i].OrganizationID == rec.OrganizationID && s.tasks[i].TaskID == rec.TaskID {
			s.tasks[i] = rec
			return nil
		}
	}
	return nil
}

func (s *Server) isStoppedNow(ctx context.Context) bool {
	return s.IsStopped != nil && s.IsStopped(ctx)
}

func (s *Server) hasExecutionBackend() bool {
	return s.Runtime != nil || strings.TrimSpace(s.UpstreamMCPURL) != ""
}

func (s *Server) effectiveJobTemplateDigest() string {
	if d := strings.TrimSpace(s.JobTemplateDigest); d != "" {
		return d
	}
	if d := strings.TrimSpace(os.Getenv("PHOTOCRAFT_JOB_TEMPLATE_DIGEST")); d != "" {
		return d
	}
	img := strings.TrimSpace(s.JobTemplateImage)
	if img == "" {
		img = strings.TrimSpace(os.Getenv("PHOTOCRAFT_JOB_TEMPLATE_IMAGE"))
	}
	if img == "" {
		img = "registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app:photocraft-v" + s.EffectiveAppVersion()
	}
	return DefaultRetouchTemplateDigest(img)
}

func (s *Server) verifyAdmission(ctx context.Context, userID, orgID, projectID, revID, srcFileID, srcArtID string, requireProject bool) (string, string, error) {
	if srcFileID != "" || !fixedMediaID.MatchString(srcArtID) {
		return "", "", &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "fixed artifact ID required"}
	}
	if err := validateSourceReferenceToken(srcFileID); err != nil {
		return "", "", err
	}
	if err := validateSourceReferenceToken(srcArtID); err != nil {
		return "", "", err
	}
	if requireProject && strings.TrimSpace(projectID) == "" {
		return "", "", &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "project_id is required"}
	}
	if s.ProjectACL != nil {
		return s.ProjectACL.VerifyProjectAccess(ctx, userID, orgID, projectID, revID, srcFileID, srcArtID)
	}
	return revID, firstNonEmpty(srcArtID, srcFileID), nil
}

// FailQueuedTasks immediately marks all unstarted queued tasks as failed with APP_STOPPED (D2),
// while preserving already-running tasks so their active K8s Jobs & commits complete cleanly.
func (s *Server) FailQueuedTasks(ctx context.Context, code, message string) int {
	s.schedMu.Lock()
	defer s.schedMu.Unlock()
	return s.failQueuedTasksLocked(ctx, code, message)
}

func (s *Server) failQueuedTasksLocked(ctx context.Context, code, message string) int {
	active, err := s.listActiveTasks(ctx)
	if err != nil {
		return 0
	}
	count := 0
	for _, rec := range active {
		if rec.Status != "queued" {
			continue
		}
		if rec.Result == nil {
			rec.Result = map[string]any{}
		}
		rec.Status = "failed"
		rec.Result["error_code"] = code
		rec.Result["message"] = message
		rec.Result["error"] = map[string]any{"code": code, "message": message}
		if s.updateTask(ctx, rec) == nil {
			count++
		}
	}
	return count
}

func (s *Server) NotifyWorker() {
	if s.wakeCh == nil {
		return
	}
	select {
	case s.wakeCh <- struct{}{}:
	default:
	}
}

func (s *Server) StartWorker(ctx context.Context) {
	s.workerOnce.Do(func() {
		interval := s.WorkerInterval
		if interval <= 0 {
			interval = 900 * time.Millisecond
		}
		if s.wakeCh == nil {
			s.wakeCh = make(chan struct{}, 1)
		}
		go func() {
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-s.wakeCh:
					stepCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
					s.StepQueue(stepCtx)
					cancel()
				case <-ticker.C:
					stepCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
					s.StepQueue(stepCtx)
					cancel()
				}
			}
		}()
	})
}

// StepQueue performs one serialized scheduling cycle:
// 1. If stopped, fail unstarted queued tasks with APP_STOPPED (D2).
// 2. Poll in-flight running tasks (K8s Job status + upstream PhotoCraft commit) to terminal state.
// 3. Dispatch queued tasks in FIFO order via Runtime CreateJob; on 409 CONCURRENCY_EXCEEDED keep task queued.
func (s *Server) StepQueue(ctx context.Context) {
	s.schedMu.Lock()
	defer s.schedMu.Unlock()

	stopped := s.isStoppedNow(ctx)
	if stopped {
		s.failQueuedTasksLocked(ctx, "APP_STOPPED", "application is stopped")
	}

	active, err := s.listActiveTasks(ctx)
	if err != nil || len(active) == 0 {
		return
	}

	jobStates := map[string]string{}
	if s.Runtime != nil {
		if st, raw, jErr := s.Runtime.Forward(ctx, http.MethodGet, "jobs", nil); jErr == nil && st >= 200 && st < 300 {
			var doc struct {
				Items []struct {
					Name   string `json:"name"`
					Status string `json:"status"`
					State  string `json:"state"`
				} `json:"items"`
			}
			if json.Unmarshal(raw, &doc) == nil {
				for _, it := range doc.Items {
					val := strings.ToLower(firstNonEmpty(it.Status, it.State))
					jobStates[it.Name] = val
				}
			}
		}
	}

	runningCount := 0
	for _, rec := range active {
		if rec.Status != "running" {
			continue
		}
		if rec.Result == nil {
			rec.Result = map[string]any{}
		}
		jobName := asString(rec.Result["job_name"])
		if jobName == "" {
			jobName = deterministicJobName(s.Spec.AppID, rec.TaskID)
		}
		jobDone := s.Runtime == nil
		jobFailed := false
		if s.Runtime != nil {
			switch jobStates[jobName] {
			case "succeeded", "completed":
				jobDone = true
			case "failed":
				jobFailed = true
			}
		}
		if jobFailed {
			rec.Status = "failed"
			rec.Result["error_code"] = "JOB_EXECUTION_FAILED"
			rec.Result["message"] = "photocraft kubernetes job failed"
			rec.Result["error"] = map[string]any{"code": "JOB_EXECUTION_FAILED", "message": "photocraft kubernetes job failed"}
			_ = s.updateTask(ctx, rec)
			continue
		}

		upstream := strings.TrimSpace(s.UpstreamMCPURL)
		upOpID := asString(rec.Result["upstream_operation_id"])
		upDone := upstream == ""
		if upstream != "" && upOpID != "" {
			upPayload, isErr, status, uErr := s.callUpstreamTool(ctx, upstream, rec.UserID, rec.OrganizationID, "", "photocraft.operation.get", map[string]any{"operation_id": upOpID})
			// A failed lookup is not a terminal edit receipt. Keep the original
			// operation pending until the engine confirms its own state.
			op, _ := upPayload["operation_id"].(string)
			if uErr == nil && status >= 200 && status < 300 && !isErr && op == upOpID {
				switch strings.ToLower(asString(upPayload["state"])) {
				case "retryable":
					// Re-enter the staged edit using its original idempotency key.
					// Never launch another runtime job for an upload interruption.
					if !stopped && removedBudgetField(rec.Params) == "" {
						tool, args := buildUpstreamToolCall(rec)
						retry, failed, _, err := s.callUpstreamTool(ctx, upstream, rec.UserID, rec.OrganizationID, "", tool, args)
						if err == nil && (failed || asString(retry["operation_id"]) != upOpID) {
							rec.Status = "failed"
							rec.Result["error_code"] = "EDIT_RECOVERY_FAILED"
							_ = s.updateTask(ctx, rec)
							continue
						}
					}
				case "completed", "succeeded":
					upDone = true
					if innerRes, ok := upPayload["result"].(map[string]any); ok {
						for _, k := range []string{"project_id", "new_revision_id", "artifacts", "layers", "metrics", "source_sha256_unchanged"} {
							if v, ok := innerRes[k]; ok {
								rec.Result[k] = v
							}
						}
					}
					if prov, ok := upPayload["provenance"].(map[string]any); ok {
						rec.Result["provenance"] = prov
					}
				case "failed", "cancelled":
					errCode, errMsg := extractUpstreamErr(upPayload)
					rec.Status = "failed"
					rec.Result["error_code"] = errCode
					rec.Result["message"] = errMsg
					rec.Result["error"] = map[string]any{"code": errCode, "message": errMsg}
					if s.Runtime != nil && jobName != "" && jobStates[jobName] == "active" {
						_, _, _ = s.Runtime.Forward(ctx, http.MethodDelete, "jobs/"+jobName, nil)
					}
					_ = s.updateTask(ctx, rec)
					continue
				}
			}
		}

		if jobDone && upDone {
			rec.Status = "succeeded"
			rec.InputPreviewURL, rec.OutputPreviewURL = "", ""
			_ = s.updateTask(ctx, rec)
			continue
		}
		runningCount++
	}

	if stopped || !s.hasExecutionBackend() {
		return
	}

	for _, rec := range active {
		// Keep frozen legacy requests readable. Never change the digest or dispatch a stripped request.
		if rec.Status != "queued" || removedBudgetField(rec.Params) != "" {
			continue
		}
		if s.Runtime == nil && runningCount >= 1 {
			break
		}
		jobName := deterministicJobName(s.Spec.AppID, rec.TaskID)
		if s.Runtime != nil {
			createReq := map[string]any{
				"taskId":         rec.TaskID,
				"template":       "retouch",
				"templateDigest": s.effectiveJobTemplateDigest(),
				"params":         buildRetouchJobParams(rec),
			}
			rawReq, _ := json.Marshal(createReq)
			st, rawResp, jErr := s.Runtime.Forward(ctx, http.MethodPost, "jobs", rawReq)
			if jErr != nil {
				break
			}
			if st == http.StatusConflict {
				code := parseRuntimeErrorCode(rawResp)
				if code == "APP_STOPPED" {
					s.failQueuedTasksLocked(ctx, "APP_STOPPED", "application is stopped")
					return
				}
				if code == "CONCURRENCY_EXCEEDED" {
					// Max concurrency (1) reached: keep remaining tasks in status="queued" for sequential auto-dispatch.
					break
				}
			}
			if st < 200 || st >= 300 {
				code := firstNonEmpty(parseRuntimeErrorCode(rawResp), "RUNTIME_JOB_REJECTED")
				if rec.Result == nil {
					rec.Result = map[string]any{}
				}
				rec.Status = "failed"
				rec.Result["error_code"] = code
				rec.Result["message"] = string(bytes.TrimSpace(rawResp))
				rec.Result["error"] = map[string]any{"code": code, "message": rec.Result["message"]}
				_ = s.updateTask(ctx, rec)
				continue
			}
			var createdDoc struct {
				Name string `json:"name"`
			}
			if json.Unmarshal(rawResp, &createdDoc) == nil && strings.TrimSpace(createdDoc.Name) != "" {
				jobName = strings.TrimSpace(createdDoc.Name)
			}
		}

		if rec.Result == nil {
			rec.Result = map[string]any{}
		}
		rec.Result["job_name"] = jobName

		if upstream := strings.TrimSpace(s.UpstreamMCPURL); upstream != "" {
			toolName, toolArgs := buildUpstreamToolCall(rec)
			upPayload, isErr, _, uErr := s.callUpstreamTool(ctx, upstream, rec.UserID, rec.OrganizationID, "", toolName, toolArgs)
			if uErr != nil {
				rec.Status = "failed"
				rec.Result["error_code"] = "UPSTREAM_UNAVAILABLE"
				rec.Result["message"] = uErr.Error()
				rec.Result["error"] = map[string]any{"code": "UPSTREAM_UNAVAILABLE", "message": uErr.Error()}
				if s.Runtime != nil {
					_, _, _ = s.Runtime.Forward(ctx, http.MethodDelete, "jobs/"+jobName, nil)
				}
				_ = s.updateTask(ctx, rec)
				continue
			}
			if isErr {
				errCode, errMsg := extractUpstreamErr(upPayload)
				rec.Status = "failed"
				rec.Result["error_code"] = errCode
				rec.Result["message"] = errMsg
				rec.Result["error"] = map[string]any{"code": errCode, "message": errMsg}
				if s.Runtime != nil {
					_, _, _ = s.Runtime.Forward(ctx, http.MethodDelete, "jobs/"+jobName, nil)
				}
				_ = s.updateTask(ctx, rec)
				continue
			}
			rec.Result["upstream_operation_id"] = asString(upPayload["operation_id"])
		}

		rec.Status = "running"
		_ = s.updateTask(ctx, rec)
		runningCount++
	}
}

func NewDefaultRuntimeForwarder(appID string) *HTTPRuntimeForwarder {
	baseURL := strings.TrimSpace(os.Getenv("STATION_RUNTIME_URL"))
	if baseURL == "" {
		return nil
	}
	tokenPath := os.Getenv("OPERATOR_ENGINE_TOKEN_PATH")
	if tokenPath == "" {
		tokenPath = "/var/run/secrets/verdantflare/operator-engine/token"
	}
	return &HTTPRuntimeForwarder{
		BaseURL:   baseURL,
		AppID:     appID,
		TokenPath: tokenPath,
		Client:    &http.Client{Timeout: 15 * time.Second},
	}
}

type HTTPRuntimeForwarder struct {
	BaseURL   string
	AppID     string
	TokenPath string
	Client    *http.Client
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
	writeJSON(w, status, map[string]any{"code": code, "errorCode": code, "error_code": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeMCPToolResult(w http.ResponseWriter, status int, id any, structured map[string]any, isError bool) {
	if structured == nil {
		structured = map[string]any{}
	}
	textBytes, _ := json.Marshal(structured)
	writeJSON(w, status, map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"result": map[string]any{
			"content": []map[string]any{
				{"type": "text", "text": string(textBytes)},
			},
			"structuredContent": structured,
			"isError":           isError,
		},
	})
}

func writeMCPToolError(w http.ResponseWriter, status int, id any, code, message string) {
	errObj := map[string]any{
		"code":        code,
		"error_code":  code,
		"message":     message,
		"http_status": status,
	}
	writeMCPToolResult(w, status, id, map[string]any{
		"code":       code,
		"error_code": code,
		"message":    message,
		"error":      errObj,
	}, true)
}

func asString(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func mapTaskStatusToOpState(status string) string {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "queued":
		return "queued"
	case "running", "executing":
		return "executing"
	case "succeeded", "completed":
		return "completed"
	case "failed":
		return "failed"
	default:
		return status
	}
}

// Public task reads can include records persisted before fixed version IDs.
// Copy fields so projecting a response never mutates a stored task.
func receiptFields(src map[string]any, keys ...string) map[string]any {
	out := map[string]any{}
	for _, key := range keys {
		if v, ok := src[key]; ok && !embeddedMedia(v) {
			if strings.HasSuffix(key, "artifact_id") && !fixedMediaID.MatchString(asString(v)) {
				continue
			}
			out[key] = v
		}
	}
	return out
}

func projectTaskReceipt(rec *TaskRecord) {
	rec.InputPreviewURL, rec.OutputPreviewURL = "", ""
	rec.Params = receiptFields(rec.Params, "operation", "tool", "output_format", "source_revision_id", "source_artifact_id", "patch_artifact_id", "mask_artifact_id")
	raw := rec.Result
	rec.Result = receiptFields(raw, "project_id", "new_revision_id", "layers", "metrics", "source_sha256_unchanged", "error_code")
	if prov, ok := raw["provenance"].(map[string]any); ok {
		rec.Result["provenance"] = receiptFields(prov, "operation_id", "source_project_id", "source_revision_id", "source_artifact_id", "patch_artifact_id", "mask_artifact_id", "source_sha256", "engine_version", "reversibility_max_diff", "psd_tools_parity")
	}
	if arts, ok := raw["artifacts"].(map[string]any); ok {
		files := map[string]any{}
		for _, slot := range []string{"png", "psd", "comparison_ab"} {
			file, _ := arts[slot].(map[string]any)
			if fixedMediaID.MatchString(asString(file["artifact_id"])) {
				files[slot] = receiptFields(file, "artifact_id", "sha256", "bytes", "mime")
			}
		}
		rec.Result["artifacts"] = files
	}
}

func buildOperationGetPayload(rec TaskRecord) map[string]any {
	out := map[string]any{
		"operation_id":    rec.TaskID,
		"task_id":         rec.TaskID,
		"state":           mapTaskStatusToOpState(rec.Status),
		"status":          rec.Status,
		"project_id":      rec.ProjectID,
		"operator_app_id": rec.AppID,
		"created_at":      rec.CreatedAt,
		"updated_at":      rec.UpdatedAt,
	}
	if len(rec.Result) > 0 {
		out["result"] = rec.Result
		if rev := asString(rec.Result["new_revision_id"]); rev != "" {
			out["new_revision_id"] = rev
		}
		if arts, ok := rec.Result["artifacts"]; ok {
			out["artifacts"] = arts
		}
		if prov, ok := rec.Result["provenance"]; ok {
			out["provenance"] = prov
		}
	}
	if rec.Status == "failed" {
		code := firstNonEmpty(asString(rec.Result["error_code"]), "EXECUTION_FAILED")
		msg := firstNonEmpty(asString(rec.Result["message"]), code)
		out["error_code"] = code
		out["error"] = map[string]any{"code": code, "message": msg}
	}
	return out
}

func buildRetouchJobParams(rec TaskRecord) map[string]any {
	op := strings.TrimPrefix(strings.TrimSpace(asString(rec.Params["tool"])), "photocraft.")
	if op == "" {
		op = strings.TrimSpace(asString(rec.Params["operation"]))
	}
	switch op {
	case "portrait_retouch", "color_grade", "apply_sfx_makeup", "add_atmosphere", "composite_patch", "export_review":
	default:
		op = "portrait_retouch"
	}
	art := firstNonEmpty(
		asString(rec.Params["resolved_artifact_id"]),
		asString(rec.Params["source_artifact_id"]),
		asString(rec.Params["input_artifact"]),
		asString(rec.Params["source_file_id"]),
	)
	outFmt := strings.ToLower(strings.TrimSpace(asString(rec.Params["output_format"])))
	switch outFmt {
	case "png", "psd", "webp":
	default:
		outFmt = "psd"
	}
	proj := strings.TrimSpace(rec.ProjectID)
	if proj == "" {
		proj = "default"
	}
	return map[string]any{
		"project_id":     proj,
		"input_artifact": sanitizeJobArtifactToken(art),
		"operation":      op,
		"output_format":  outFmt,
	}
}

func buildUpstreamToolCall(rec TaskRecord) (string, map[string]any) {
	tool := strings.TrimSpace(asString(rec.Params["tool"]))
	if tool == "" {
		op := firstNonEmpty(asString(rec.Params["operation"]), "portrait_retouch")
		if strings.HasPrefix(op, "photocraft.") {
			tool = op
		} else {
			tool = "photocraft." + op
		}
	}
	args := cloneWithoutKeys(rec.Params, "tool", "operation", "output_format", "input_artifact", "resolved_artifact_id")
	args["project_id"] = rec.ProjectID
	if asString(args["idempotency_key"]) == "" {
		args["idempotency_key"] = firstNonEmpty(rec.IdempotencyKey, rec.TaskID)
	}
	if asString(args["source_artifact_id"]) == "" && asString(args["source_file_id"]) == "" {
		if inArt := firstNonEmpty(asString(rec.Params["resolved_artifact_id"]), asString(rec.Params["input_artifact"])); inArt != "" {
			args["source_artifact_id"] = inArt
		}
	}
	return tool, args
}

func extractUpstreamErr(payload map[string]any) (string, string) {
	if errMap, ok := payload["error"].(map[string]any); ok {
		code := firstNonEmpty(asString(errMap["code"]), asString(errMap["error_code"]), "UPSTREAM_FAILED")
		msg := firstNonEmpty(asString(errMap["message"]), code)
		return code, msg
	}
	code := firstNonEmpty(asString(payload["error_code"]), asString(payload["code"]), "UPSTREAM_FAILED")
	msg := firstNonEmpty(asString(payload["message"]), code)
	return code, msg
}

func validateROIBoxArg(raw any) error {
	arr, ok := raw.([]any)
	if !ok || len(arr) != 4 {
		return &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "roi_box must be [x1, y1, x2, y2]"}
	}
	var vals [4]int
	for i, item := range arr {
		switch n := item.(type) {
		case float64:
			if n != float64(int(n)) {
				return &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "roi_box coordinates must be integers"}
			}
			vals[i] = int(n)
		case int:
			vals[i] = n
		default:
			return &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "roi_box coordinates must be integers"}
		}
	}
	if vals[0] < 0 || vals[1] < 0 || vals[2] <= vals[0] || vals[3] <= vals[1] {
		return &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "invalid roi_box coordinates"}
	}
	return nil
}
