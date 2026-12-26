package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"
)

// ControlError carries an explicit HTTP status and canonical error code for UI & MCP CallToolResult errors.
type ControlError struct {
	Status  int
	Code    string
	Message string
}

func (e *ControlError) Error() string {
	if e == nil {
		return ""
	}
	if strings.TrimSpace(e.Message) != "" {
		return e.Message
	}
	return e.Code
}

var (
	ErrPermissionDenied = &ControlError{Status: http.StatusForbidden, Code: "PERMISSION_DENIED", Message: "permission denied for target project"}
	ErrAssetNotFound    = &ControlError{Status: http.StatusNotFound, Code: "ASSET_NOT_FOUND", Message: "target project or referenced asset not found"}
)

func ErrorCodeOf(err error) (int, string) {
	if err == nil {
		return http.StatusOK, ""
	}
	var ce *ControlError
	if errors.As(err, &ce) && ce != nil {
		st := ce.Status
		if st <= 0 {
			st = http.StatusBadRequest
		}
		code := ce.Code
		if code == "" {
			code = "INTERNAL_ERROR"
		}
		return st, code
	}
	if errors.Is(err, ErrIdempotencyConflict) {
		return http.StatusConflict, "IDEMPOTENCY_CONFLICT"
	}
	return http.StatusInternalServerError, "INTERNAL_ERROR"
}

// JobParamRule strictly mirrors verdantflare-station-runtime/internal/operatorengine.ParamRule
// (preserving capitalized field names during json.Marshal) so canonical templateDigest matches 100%.
type JobParamRule struct {
	Type     string
	Enum     []string
	MaxLen   int
	EnvName  string
	Required bool
}

// JobTemplateManifest strictly mirrors verdantflare-station-runtime/internal/operatorengine.JobTemplateManifest.
type JobTemplateManifest struct {
	Name                    string                  `json:"name"`
	Image                   string                  `json:"image"`
	MaxConcurrency          int                     `json:"maxConcurrency"`
	RequiresGPU             bool                    `json:"requiresGPU"`
	ActiveDeadlineSeconds   int64                   `json:"activeDeadlineSeconds"`
	TTLSecondsAfterFinished int32                   `json:"ttlSecondsAfterFinished"`
	ModelsReadOnlyMount     string                  `json:"modelsReadOnlyMount"`
	Params                  map[string]JobParamRule `json:"params"`
}

// ComputeJobTemplateDigest parses raw operator/job-templates/*.json bytes and produces
// the exact canonical sha256:<hex> digest expected by station-runtime handleCreateJob.
func ComputeJobTemplateDigest(raw []byte) (string, error) {
	var m JobTemplateManifest
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return "", err
	}
	if m.MaxConcurrency <= 0 {
		m.MaxConcurrency = 1
	}
	canon, err := json.Marshal(m)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(canon)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// DefaultRetouchTemplateDigest computes the canonical digest for charts/photocraft/operator/job-templates/retouch.json.
func DefaultRetouchTemplateDigest(image string) string {
	if strings.TrimSpace(image) == "" {
		image = "registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app:photocraft-v0.1.20"
	}
	m := JobTemplateManifest{
		Name:                    "retouch",
		Image:                   strings.TrimSpace(image),
		MaxConcurrency:          1,
		RequiresGPU:             false,
		ActiveDeadlineSeconds:   600,
		TTLSecondsAfterFinished: 300,
		ModelsReadOnlyMount:     "/models",
		Params: map[string]JobParamRule{
			"project_id": {
				Type:     "string",
				Required: true,
				MaxLen:   128,
				EnvName:  "PHOTOCRAFT_PROJECT_ID",
			},
			"input_artifact": {
				Type:     "artifact_id",
				Required: true,
				EnvName:  "PHOTOCRAFT_INPUT_ARTIFACT",
			},
			"operation": {
				Type:     "string",
				Required: true,
				Enum:     []string{"portrait_retouch", "color_grade", "apply_sfx_makeup", "add_atmosphere", "composite_patch", "export_review"},
				EnvName:  "PHOTOCRAFT_OPERATION",
			},
			"output_format": {
				Type:     "string",
				Required: false,
				Enum:     []string{"png", "psd", "webp"},
				EnvName:  "PHOTOCRAFT_OUTPUT_FORMAT",
			},
		},
	}
	canon, err := json.Marshal(m)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(canon)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// RuntimeStopGate probes Station Runtime's stop gate without mutating workload scale.
type RuntimeStopGate struct {
	Runtime RuntimeForwarder
	TTL     time.Duration

	mu        sync.Mutex
	checkedAt time.Time
	stopped   bool
}

func (g *RuntimeStopGate) IsStopped(ctx context.Context) bool {
	if g == nil || g.Runtime == nil {
		return false
	}
	ttl := g.TTL
	if ttl <= 0 {
		ttl = 800 * time.Millisecond
	}
	g.mu.Lock()
	if !g.checkedAt.IsZero() && time.Since(g.checkedAt) < ttl {
		cached := g.stopped
		g.mu.Unlock()
		return cached
	}
	g.mu.Unlock()

	probeCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	status, raw, err := g.Runtime.Forward(probeCtx, http.MethodPost, "warm", []byte(`{}`))
	stopped := false
	if err == nil && status == http.StatusConflict {
		if parseRuntimeErrorCode(raw) == "APP_STOPPED" {
			stopped = true
		}
	}
	g.mu.Lock()
	g.checkedAt = time.Now()
	g.stopped = stopped
	g.mu.Unlock()
	return stopped
}

func parseRuntimeErrorCode(raw []byte) string {
	var doc map[string]any
	if json.Unmarshal(raw, &doc) != nil {
		return ""
	}
	for _, k := range []string{"error_code", "errorCode", "code"} {
		if v, ok := doc[k].(string); ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// ProjectVerifier validates caller read/write access against app-project before task admission.
type ProjectVerifier interface {
	VerifyBudgetSource(ctx context.Context, userID, orgID, projectID, revisionID, artifactID string, write bool) error
	VerifyProjectAccess(ctx context.Context, userID, orgID, projectID, revisionID, sourceFileID, sourceArtifactID string) (resolvedRevID string, resolvedArtID string, err error)
}

// AppProjectACLClient calls app-project /internal/v1/project/open to enforce org & project ACL pre-admission.
type AppProjectACLClient struct {
	BaseURL      string
	ServiceToken string
	Client       *http.Client
}

func NewAppProjectACLClientFromEnv(getenv func(string) string) *AppProjectACLClient {
	if getenv == nil {
		getenv = os.Getenv
	}
	baseURL := strings.TrimRight(strings.TrimSpace(getenv("PHOTOCRAFT_PROJECT_URL")), "/")
	if baseURL == "" {
		return nil
	}
	tok := strings.TrimSpace(getenv("PHOTOCRAFT_PROJECT_SERVICE_TOKEN"))
	if tok == "" {
		tok = strings.TrimSpace(getenv("PHOTOCRAFT_INTERNAL_TOKEN"))
	}
	tlsCfg := &tls.Config{MinVersion: tls.VersionTLS12, InsecureSkipVerify: true}
	if caPEM := strings.TrimSpace(getenv("PHOTOCRAFT_PROJECT_CA_PEM")); caPEM != "" {
		pool := x509.NewCertPool()
		if pool.AppendCertsFromPEM([]byte(caPEM)) {
			tlsCfg = &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: pool}
		}
	}
	return &AppProjectACLClient{
		BaseURL:      baseURL,
		ServiceToken: tok,
		Client: &http.Client{
			Timeout:   15 * time.Second,
			Transport: &http.Transport{TLSClientConfig: tlsCfg},
		},
	}
}

func validateSourceReferenceToken(ref string) error {
	trimmed := strings.TrimSpace(ref)
	if trimmed == "" {
		return nil
	}
	lower := strings.ToLower(trimmed)
	if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "file://") ||
		strings.Contains(trimmed, "..") || strings.HasPrefix(trimmed, "/") || strings.Contains(trimmed, "\\") {
		return &ControlError{Status: http.StatusBadRequest, Code: "FORBIDDEN_SOURCE_REFERENCE", Message: "external URLs and traversal paths are forbidden"}
	}
	return nil
}

func (c *AppProjectACLClient) VerifyProjectAccess(ctx context.Context, userID, orgID, projectID, revisionID, sourceFileID, sourceArtifactID string) (string, string, error) {
	return c.verifySource(ctx, userID, orgID, projectID, revisionID, sourceFileID, sourceArtifactID, false, false)
}

func (c *AppProjectACLClient) VerifyBudgetSource(ctx context.Context, userID, orgID, projectID, revisionID, artifactID string, write bool) error {
	if c == nil || c.BaseURL == "" || revisionID == "" || !fixedMediaID.MatchString(artifactID) {
		return ErrAssetNotFound
	}
	_, _, err := c.verifySource(ctx, userID, orgID, projectID, revisionID, "", artifactID, true, write)
	return err
}

func (c *AppProjectACLClient) verifySource(ctx context.Context, userID, orgID, projectID, revisionID, sourceFileID, sourceArtifactID string, quote, write bool) (string, string, error) {
	projectID = strings.TrimSpace(projectID)
	if projectID == "" {
		return "", "", &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "project_id is required"}
	}
	if err := validateSourceReferenceToken(sourceFileID); err != nil {
		return "", "", err
	}
	if err := validateSourceReferenceToken(sourceArtifactID); err != nil {
		return "", "", err
	}
	if c == nil || c.BaseURL == "" {
		return revisionID, firstNonEmpty(sourceArtifactID, sourceFileID), nil
	}
	payload := map[string]any{"project_id": projectID}
	if strings.TrimSpace(revisionID) != "" {
		payload["revision_id"] = strings.TrimSpace(revisionID)
	}
	path := "/internal/v1/project/open"
	if quote {
		path = "/internal/v1/project/budget_source"
		payload["artifact_id"] = sourceArtifactID
		payload["require_write"] = write
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+path, bytes.NewReader(body))
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept-Encoding", "identity")
	req.Header.Set("X-User-Id", userID)
	req.Header.Set("X-Organization-Id", orgID)
	req.Header.Set("X-Request-Id", newUUIDv7())
	if c.ServiceToken != "" {
		req.Header.Set("Authorization", "Bearer "+c.ServiceToken)
	}
	cli := c.Client
	if cli == nil {
		cli = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := cli.Do(req)
	if err != nil {
		return "", "", &ControlError{Status: http.StatusBadGateway, Code: "PROJECT_OPEN_FAILED", Message: err.Error()}
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return "", "", ErrPermissionDenied
	}
	if resp.StatusCode == http.StatusNotFound {
		return "", "", ErrAssetNotFound
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", "", &ControlError{Status: http.StatusBadGateway, Code: "PROJECT_OPEN_FAILED", Message: fmt.Sprintf("project open returned %d", resp.StatusCode)}
	}
	var snap struct {
		CanWrite   bool   `json:"can_write"`
		ProjectID  string `json:"project_id"`
		RevisionID string `json:"revision_id"`
		Manifest   struct {
			Files []struct {
				Ref struct {
					Store    string `json:"store_id"`
					Artifact string `json:"artifact_id"`
					Version  string `json:"version_id"`
				} `json:"content_ref"`
			} `json:"files"`
		} `json:"manifest"`
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil || json.Unmarshal(raw, &snap) != nil || snap.ProjectID != projectID ||
		snap.RevisionID == "" || revisionID != "" && snap.RevisionID != revisionID {
		return "", "", ErrAssetNotFound
	}
	if write && !snap.CanWrite {
		return "", "", ErrPermissionDenied
	}
	var store, artifact string
	for _, file := range snap.Manifest.Files {
		if "vfa1_"+file.Ref.Version != sourceArtifactID {
			continue
		}
		if file.Ref.Store == "" || file.Ref.Artifact == "" || store != "" && (store != file.Ref.Store || artifact != file.Ref.Artifact) {
			return "", "", ErrAssetNotFound
		}
		store, artifact = file.Ref.Store, file.Ref.Artifact
	}
	if store == "" {
		return "", "", ErrAssetNotFound
	}
	return snap.RevisionID, sourceArtifactID, nil
}

func newUUIDv7() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	b[6] = (b[6] & 0x0f) | 0x70
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

var sanitizeArtifactChars = regexp.MustCompile(`[^a-zA-Z0-9._:-]+`)

func sanitizeJobArtifactToken(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "art_input"
	}
	s = sanitizeArtifactChars.ReplaceAllString(s, "_")
	s = strings.TrimLeft(s, "._:-")
	if s == "" {
		return "art_input"
	}
	if len(s) > 120 {
		s = s[:120]
	}
	return s
}

func deterministicJobName(appID, taskID string) string {
	cleanTask := strings.ToLower(strings.ReplaceAll(taskID, "_", "-"))
	name := appID + "-" + cleanTask
	if len(name) > 63 {
		name = strings.TrimRight(name[:63], "-")
	}
	return name
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if t := strings.TrimSpace(v); t != "" {
			return t
		}
	}
	return ""
}
