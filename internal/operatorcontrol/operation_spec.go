package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const specPath = "/internal/v1/photocraft/operation-spec"

type specIdentity struct{ org, user, request, project string }
type specObject = map[string]any

// Decode only bounded, unambiguous JSON. This applies to upstream receipts too.
func specJSON(r io.Reader) specObject {
	b, err := io.ReadAll(io.LimitReader(r, 65537))
	if err != nil || len(b) > 65536 || !utf8.Valid(b) {
		return nil
	}
	d := json.NewDecoder(bytes.NewReader(b))
	var visit func(int) bool
	visit = func(depth int) bool {
		if depth > 20 {
			return false
		}
		token, e := d.Token()
		if e != nil {
			return false
		}
		switch token {
		case json.Delim('{'), json.Delim('['):
			seen := map[string]bool{}
			for d.More() {
				if token == json.Delim('{') {
					key, e := d.Token()
					k, ok := key.(string)
					if e != nil || !ok || seen[k] {
						return false
					}
					seen[k] = true
				}
				if !visit(depth + 1) {
					return false
				}
			}
			_, e = d.Token()
		}
		return e == nil
	}
	var obj specObject
	if !visit(0) || json.Unmarshal(b, &obj) != nil {
		return nil
	}
	return obj
}

func validSpecField(key string, v any, prop specObject) bool {
	switch prop["type"] {
	case "string":
		s, ok := v.(string)
		if !ok || s == "" || s != strings.TrimSpace(s) || strings.ContainsAny(s, "/\\:\x00\r\n") || s == "." || s == ".." {
			return false
		}
		if allowed, ok := prop["enum"].([]string); ok && !slices.Contains(allowed, s) {
			return false
		}
		if strings.HasSuffix(key, "artifact_id") {
			return fixedMediaID.MatchString(s)
		}
		if key == "project_id" || key == "source_revision_id" {
			return fixedMediaID.MatchString("vfa1_" + s)
		}
		return true
	case "integer", "number":
		n, ok := v.(float64)
		if !ok || prop["type"] == "integer" && (math.Trunc(n) != n || math.Abs(n) > 9007199254740991) {
			return false
		}
		switch key {
		case "timeout_seconds", "normalized_length":
			return n > 0
		case "feather_px", "grain_seed":
			return n >= 0
		case "opacity", "midground_opacity", "foreground_opacity", "lut_opacity":
			return n >= 0 && n <= 1
		}
		return true
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "object":
		_, ok := v.(specObject)
		return ok
	case "array":
		a, ok := v.([]any)
		if !ok {
			return false
		}
		switch key {
		case "crop_box", "roi_box":
			return validateROIBoxArg(a) == nil
		case "normalized_center", "tint_rgb":
			rgb := key == "tint_rgb"
			if rgb && len(a) != 3 || !rgb && len(a) != 2 {
				return false
			}
			for _, x := range a {
				n, ok := x.(float64)
				if !ok || n < 0 || rgb && (n > 255 || math.Trunc(n) != n) || !rgb && n > 1 {
					return false
				}
			}
			return true
		case "control_points":
			for _, x := range a {
				p, ok := x.(specObject)
				if !ok {
					return false
				}
				for _, k := range []string{"x", "y", "dx", "dy"} {
					if _, ok := p[k].(float64); !ok {
						return false
					}
				}
				for k, x := range p {
					switch k {
					case "x", "y", "dx", "dy":
					case "radius":
						if r, ok := x.(float64); !ok || r <= 0 {
							return false
						}
					default:
						return false
					}
				}
			}
			return true
		}
	}
	return false
}

func operationOutputs(name string) int {
	switch name {
	case "photocraft.operation.get", "photocraft.document.inspect":
		return 0
	case "photocraft.portrait_retouch", "photocraft.color_grade", "photocraft.apply_sfx_makeup", "photocraft.add_atmosphere", "photocraft.composite_patch", "photocraft.export_review":
		return 3
	}
	return -1
}

func (s *Server) operationSpec(w http.ResponseWriter, r *http.Request) {
	token := os.Getenv("PHOTOCRAFT_IMAGE_SPEC_TOKEN")
	if len(token) < 32 || strings.ContainsAny(token, " \t\r\n") || token == s.StudioToken || token == s.UpstreamMCPToken || len(r.Header.Values("Authorization")) != 1 || subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+token)) != 1 {
		w.WriteHeader(403)
		return
	}
	for _, k := range []string{"X-Organization-Id", "X-User-Id", "X-Request-Id", "Content-Type"} {
		if len(r.Header.Values(k)) != 1 || strings.TrimSpace(r.Header.Get(k)) == "" {
			w.WriteHeader(400)
			return
		}
	}
	if r.Method != "POST" || r.URL.RawQuery != "" || r.Header.Get("Content-Type") != "application/json" {
		w.WriteHeader(400)
		return
	}
	if len(r.Header.Values("X-PhotoCraft-Version")) != 1 || r.Header.Get("X-PhotoCraft-Version") != s.EffectiveAppVersion() {
		w.WriteHeader(409)
		return
	}
	id := specIdentity{org: r.Header.Get("X-Organization-Id"), user: r.Header.Get("X-User-Id"), request: r.Header.Get("X-Request-Id")}
	req := specJSON(r.Body)
	name, _ := req["tool"].(string)
	args, _ := req["arguments"].(specObject)
	n := operationOutputs(name)
	if n < 0 {
		w.WriteHeader(404)
		return
	}
	if len(req) != 2 || args == nil || embeddedMedia(args) {
		w.WriteHeader(400)
		return
	}
	var found bool
	for _, tool := range s.Spec.EffectiveTools() {
		if tool.Name != name {
			continue
		}
		found = true
		props, _ := tool.InputSchema["properties"].(specObject)
		for _, k := range tool.RequiredFields {
			if k != "idempotency_key" && args[k] == nil {
				w.WriteHeader(400)
				return
			}
		}
		for k, v := range args {
			p, _ := props[k].(specObject)
			if !validSpecField(k, v, p) {
				w.WriteHeader(400)
				return
			}
		}
	}
	if !found {
		w.WriteHeader(404)
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
	defer cancel()
	out := specObject{"operation": strings.TrimPrefix(name, "photocraft."), "output_count": n, "execution_source": "unknown"}
	if os.Getenv("PHOTOCRAFT_EXECUTION_SOURCE") == "internal" {
		out["execution_source"] = "internal"
	}
	if name == "photocraft.operation.get" {
		task := args["operation_id"].(string)
		rec, ok, err := s.getTask(ctx, id.org, task)
		if err != nil {
			w.WriteHeader(503)
			return
		}
		if !ok || rec.TaskID != task || rec.OrganizationID != id.org || rec.UserID != id.user || rec.ProjectID == "" {
			w.WriteHeader(404)
			return
		}
		id.project = rec.ProjectID
		// Project uses omitempty and rejects an explicit false for read-only access.
		body := specObject{"project_id": id.project}
		if rev, ok := rec.Params["source_revision_id"].(string); ok && rev != "" {
			body["revision_id"] = rev
		}
		receipt, status := id.post(ctx, "PROJECT", "/internal/v1/project/budget_access", body)
		if status != 200 {
			w.WriteHeader(status)
			return
		}
		basis, _ := receipt["basis"].(specObject)
		if receipt["tool"] != "project.open" || receipt["status"] != "free" || basis["operation"] != "open" || basis["require_write"] != false || basis["count"] != float64(1) {
			w.WriteHeader(502)
			return
		}
	} else {
		id.project = args["project_id"].(string)
		if status := id.sources(ctx, args, out, n > 0); status != 200 {
			w.WriteHeader(status)
			return
		}
	}
	w.Header().Set("X-PhotoCraft-Version", s.EffectiveAppVersion())
	w.Header().Set("X-Request-Id", id.request)
	writeJSON(w, 200, out)
}

func (id specIdentity) post(ctx context.Context, service, path string, body specObject) (specObject, int) {
	key := "PHOTOCRAFT_SPEC_" + service
	base, e := url.Parse(os.Getenv(key + "_URL"))
	token := os.Getenv(key + "_TOKEN")
	if e != nil || base.Scheme != "https" || base.Hostname() == "" || base.User != nil || strings.Trim(base.Path, "/") != "" || base.RawQuery != "" || base.Fragment != "" || len(token) < 32 || token == os.Getenv("PHOTOCRAFT_IMAGE_SPEC_TOKEN") {
		return nil, 503
	}
	data, e := json.Marshal(body)
	if e != nil {
		return nil, 400
	}
	req, e := http.NewRequestWithContext(ctx, "POST", "https://"+base.Host+path, bytes.NewReader(data))
	if e != nil {
		return nil, 503
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("X-Request-Id", id.request)
	req.Header.Set("X-Organization-Id", id.org)
	req.Header.Set("X-User-Id", id.user)
	req.Header.Set("X-Project-Id", id.project)
	client := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	res, e := client.Do(req)
	if e != nil {
		return nil, 503
	}
	defer res.Body.Close()
	switch res.StatusCode {
	case 400, 403, 404, 409:
		return nil, res.StatusCode
	case 200:
	default:
		return nil, 503
	}
	obj := specJSON(res.Body)
	if len(res.Header.Values("X-Request-Id")) != 1 || res.Header.Get("X-Request-Id") != id.request || obj == nil {
		return nil, 502
	}
	return obj, 200
}

func (id specIdentity) sources(ctx context.Context, a, out specObject, write bool) int {
	rev := a["source_revision_id"]
	limit := int64(512 << 20)
	if raw := os.Getenv("PHOTOCRAFT_MAX_FILE_BYTES"); raw != "" {
		var err error
		limit, err = strconv.ParseInt(raw, 10, 64)
		if err != nil || limit <= 0 {
			return 503
		}
	}
	for _, key := range []string{"source_artifact_id", "patch_artifact_id", "mask_artifact_id"} {
		media, ok := a[key].(string)
		if !ok {
			continue
		}
		p, status := id.post(ctx, "PROJECT", "/internal/v1/project/budget_source", specObject{"project_id": id.project, "revision_id": rev, "artifact_id": media, "require_write": write})
		if status != 200 {
			return status
		}
		manifest, _ := p["manifest"].(specObject)
		files, _ := manifest["files"].([]any)
		if p["project_id"] != id.project || p["revision_id"] != rev || write && p["can_write"] != true || len(files) != 1 {
			return 502
		}
		file, _ := files[0].(specObject)
		ref, _ := file["content_ref"].(specObject)
		if len(ref) != 3 || ref["version_id"] != media[5:] || ref["store_id"] == nil || ref["artifact_id"] == nil {
			return 502
		}
		args := specObject{"mode": "metadata", "content_ref": ref, "access": specObject{"project_id": id.project, "project_revision_id": rev}}
		q, status := id.post(ctx, "ARTIFACT", "/v2/artifacts/media/budget", specObject{"tool": "artifact.read", "arguments": args})
		if status != 200 {
			return status
		}
		b, _ := q["basis"].(specObject)
		size, ok := b["size_bytes"].(float64)
		if q["tool"] != "artifact.read" || q["status"] != "free" || b["mode"] != "metadata" || b["operation"] != "read" || b["count"] != float64(1) || !ok || size < 0 || math.Trunc(size) != size {
			return 502
		}
		if size > float64(limit) {
			return 413
		}
		if key != "source_artifact_id" {
			continue
		}
		out["size_bytes"] = size
		width, _ := b["width"].(float64)
		height, _ := b["height"].(float64)
		_, hasW := b["width"]
		_, hasH := b["height"]
		if hasW || hasH {
			if width <= 0 || height <= 0 || math.Trunc(width) != width || math.Trunc(height) != height {
				return 502
			}
			if write {
				maxW, maxH := 3840, 2160
				for key, dst := range map[string]*int{"PHOTOCRAFT_MAX_WIDTH": &maxW, "PHOTOCRAFT_MAX_HEIGHT": &maxH} {
					if raw := os.Getenv(key); raw != "" {
						v, e := strconv.Atoi(raw)
						if e != nil || v < 1 {
							return 503
						}
						*dst = v
					}
				}
				if max(width, height) > float64(max(maxW, maxH)) || width*height > float64(maxW)*float64(maxH) {
					return 413
				}
			}
			out["width"] = width
			out["height"] = height
		}
		for _, field := range []string{"crop_box", "roi_box"} {
			if box, ok := a[field].([]any); ok {
				if out["width"] == nil {
					return 503
				}
				if box[2].(float64) > width || box[3].(float64) > height {
					return 400
				}
			}
		}
	}
	return 200
}
