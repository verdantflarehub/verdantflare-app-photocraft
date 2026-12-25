package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// fakePGRow and fakePGRows simulate PostgreSQL storage in memory while validating real SQL DDL/DML statements.
type fakePGTableRow struct {
	seq          int64
	taskID       string
	orgID        string
	projectID    string
	idemKey      string
	paramsDigest string
	status       string
	recordJSON   string
}

type fakePGDB struct {
	mu      sync.Mutex
	ddls    []string
	nextSeq int64
	rows    []fakePGTableRow
	closed  bool
}

type singleRow struct {
	vals []any
	err  error
}

func (r *singleRow) Scan(dest ...any) error {
	if r.err != nil {
		return r.err
	}
	for i := range dest {
		switch d := dest[i].(type) {
		case *int64:
			*d = r.vals[i].(int64)
		case *string:
			*d = r.vals[i].(string)
		case *[]byte:
			*d = append([]byte(nil), r.vals[i].([]byte)...)
		}
	}
	return nil
}

type sliceRows struct {
	items [][]byte
	idx   int
}

func (r *sliceRows) Close()                                       {}
func (r *sliceRows) Err() error                                   { return nil }
func (r *sliceRows) CommandTag() pgconn.CommandTag                { return pgconn.CommandTag{} }
func (r *sliceRows) FieldDescriptions() []pgconn.FieldDescription { return nil }
func (r *sliceRows) Values() ([]any, error)                       { return nil, nil }
func (r *sliceRows) RawValues() [][]byte                          { return nil }
func (r *sliceRows) Conn() *pgx.Conn                              { return nil }
func (r *sliceRows) Next() bool {
	r.idx++
	return r.idx <= len(r.items)
}
func (r *sliceRows) Scan(dest ...any) error {
	*(dest[0].(*[]byte)) = append([]byte(nil), r.items[r.idx-1]...)
	return nil
}

func (db *fakePGDB) Close() {
	db.mu.Lock()
	db.closed = true
	db.mu.Unlock()
}

func (db *fakePGDB) Exec(_ context.Context, sql string, args ...any) (pgconn.CommandTag, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	trimmed := strings.TrimSpace(sql)
	switch {
	case strings.HasPrefix(trimmed, "CREATE "):
		db.ddls = append(db.ddls, trimmed)
		return pgconn.NewCommandTag("CREATE"), nil
	case strings.HasPrefix(trimmed, "INSERT INTO"):
		db.nextSeq++
		db.rows = append(db.rows, fakePGTableRow{
			seq:          db.nextSeq,
			taskID:       args[0].(string),
			orgID:        args[4].(string),
			projectID:    args[5].(string),
			idemKey:      args[6].(string),
			paramsDigest: args[7].(string),
			status:       args[8].(string),
			recordJSON:   args[9].(string),
		})
		return pgconn.NewCommandTag("INSERT 0 1"), nil
	case strings.HasPrefix(trimmed, "UPDATE "):
		status := args[0].(string)
		recJSON := args[1].(string)
		orgID := args[3].(string)
		taskID := args[4].(string)
		for i := range db.rows {
			if db.rows[i].orgID == orgID && db.rows[i].taskID == taskID {
				db.rows[i].status = status
				db.rows[i].recordJSON = recJSON
			}
		}
		return pgconn.NewCommandTag("UPDATE 1"), nil
	}
	return pgconn.CommandTag{}, nil
}

func (db *fakePGDB) QueryRow(_ context.Context, sql string, args ...any) pgx.Row {
	db.mu.Lock()
	defer db.mu.Unlock()
	switch {
	case strings.Contains(sql, "COALESCE(MAX(seq)"):
		return &singleRow{vals: []any{db.nextSeq + 1}}
	case strings.Contains(sql, "AND idempotency_key = $3"):
		orgID, projID, idem := args[0].(string), args[1].(string), args[2].(string)
		for _, row := range db.rows {
			if row.orgID == orgID && row.projectID == projID && row.idemKey == idem {
				return &singleRow{vals: []any{row.paramsDigest, []byte(row.recordJSON)}}
			}
		}
		return &singleRow{err: pgx.ErrNoRows}
	case strings.Contains(sql, "AND task_id = $2"):
		orgID, taskID := args[0].(string), args[1].(string)
		for _, row := range db.rows {
			if row.orgID == orgID && row.taskID == taskID {
				return &singleRow{vals: []any{[]byte(row.recordJSON)}}
			}
		}
		return &singleRow{err: pgx.ErrNoRows}
	}
	return &singleRow{err: pgx.ErrNoRows}
}

func (db *fakePGDB) Query(_ context.Context, sql string, args ...any) (pgx.Rows, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	if strings.Contains(sql, "status IN ('queued', 'running')") {
		var out [][]byte
		for i := 0; i < len(db.rows); i++ {
			row := db.rows[i]
			if row.status == "queued" || row.status == "running" {
				out = append(out, []byte(row.recordJSON))
			}
		}
		return &sliceRows{items: out}, nil
	}
	orgID := args[0].(string)
	projID := ""
	if len(args) > 1 {
		projID = args[1].(string)
	}
	var out [][]byte
	for i := len(db.rows) - 1; i >= 0; i-- {
		row := db.rows[i]
		if row.orgID != orgID {
			continue
		}
		if strings.Contains(sql, "project_id = $2") && row.projectID != projID {
			continue
		}
		out = append(out, []byte(row.recordJSON))
	}
	return &sliceRows{items: out}, nil
}

func TestPostgresLedgerReinstallRecoveryEtcdAndStudioBundleParity(t *testing.T) {
	for _, spec := range []OperatorSpec{PhotoCraftSpec()} {
		t.Run(spec.AppID, func(t *testing.T) {
			schema, err := SchemaForApp(spec.AppID)
			if err != nil {
				t.Fatalf("SchemaForApp: %v", err)
			}
			db := &fakePGDB{}
			store1, err := NewPostgresTaskStore(context.Background(), db, schema)
			if err != nil {
				t.Fatalf("NewPostgresTaskStore: %v", err)
			}
			if len(db.ddls) < 3 || !strings.Contains(db.ddls[0], `"`+schema+`"."tasks"`) {
				t.Fatalf("expected schema-qualified CREATE TABLE for %s, got %v", schema, db.ddls)
			}

			srv1 := NewServer(spec)
			srv1.Store = store1
			srv1.StudioToken = "studio-secret-token-0123456789abcdef0123456789"

			// Submit task into PG ledger before default remove
			uiPayload := `{"projectId":"prj-s9","idempotencyKey":"s9-key-1","sourceArtifactId":"vfa1_00000000-0000-7000-8000-000000000001","params":{"source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","prompt":"s9"}}`
			reqCreate := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(uiPayload))
			reqCreate.Header.Set("X-User-Id", "u1")
			reqCreate.Header.Set("X-Organization-Id", "org-s9")
			wCreate := httptest.NewRecorder()
			srv1.ServeHTTP(wCreate, reqCreate)
			if wCreate.Code != http.StatusCreated {
				t.Fatalf("create task failed: %d %s", wCreate.Code, wCreate.Body.String())
			}
			srv1.Close()

			// Simulate S9 reinstall: new Server + new PostgresTaskStore against preserved app_<appId> schema
			store2, err := NewPostgresTaskStore(context.Background(), db, schema)
			if err != nil {
				t.Fatalf("reinstall NewPostgresTaskStore: %v", err)
			}
			srv2 := NewServer(spec)
			srv2.Store = store2
			srv2.StudioToken = "studio-secret-token-0123456789abcdef0123456789"

			reqList := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
			reqList.Header.Set("X-User-Id", "u1")
			reqList.Header.Set("X-Organization-Id", "org-s9")
			wList := httptest.NewRecorder()
			srv2.ServeHTTP(wList, reqList)
			if wList.Code != http.StatusOK || !strings.Contains(wList.Body.String(), `"s9-key-1"`) {
				t.Fatalf("reinstall failed to recover persisted task from %s: %d %s", schema, wList.Code, wList.Body.String())
			}

			// Studio endpoints enforce STUDIO_APP_*_TOKEN (fail closed without/wrong token) and byte-exact SHA-256 parity
			wForbidden := httptest.NewRecorder()
			srv2.ServeHTTP(wForbidden, httptest.NewRequest(http.MethodGet, StudioDeclarationPath, nil))
			if wForbidden.Code != http.StatusForbidden {
				t.Fatalf("expected 403 without studio token, got %d", wForbidden.Code)
			}

			exportDir := t.TempDir()
			if err := srv2.ExportStudioDir(exportDir); err != nil {
				t.Fatalf("ExportStudioDir: %v", err)
			}
			diskDecl, _ := os.ReadFile(filepath.Join(exportDir, "dashboard-declaration.json"))
			diskIdx, _ := os.ReadFile(filepath.Join(exportDir, "asset-index.json"))
			diskReg, _ := os.ReadFile(filepath.Join(exportDir, "registration.json"))

			for _, tc := range []struct {
				path string
				disk []byte
			}{
				{StudioDeclarationPath, diskDecl},
				{StudioAssetIndexPath, diskIdx},
			} {
				req := httptest.NewRequest(http.MethodGet, tc.path, nil)
				req.Header.Set("Authorization", "Bearer "+srv2.StudioToken)
				w := httptest.NewRecorder()
				srv2.ServeHTTP(w, req)
				if w.Code != http.StatusOK || !bytes.Equal(w.Body.Bytes(), tc.disk) {
					t.Fatalf("byte mismatch on %s: http=%s disk=%s", tc.path, w.Body.String(), string(tc.disk))
				}
			}

			// Verify asset-index.json sha256 matches index.html bytes AND artifactDigest in declaration
			reqHTML := httptest.NewRequest(http.MethodGet, StudioAssetPathPrefix+"index.html", nil)
			reqHTML.Header.Set("Authorization", "Bearer "+srv2.StudioToken)
			wHTML := httptest.NewRecorder()
			srv2.ServeHTTP(wHTML, reqHTML)
			if wHTML.Code != http.StatusOK {
				t.Fatalf("fetch index.html failed: %d", wHTML.Code)
			}
			htmlSum := sha256.Sum256(wHTML.Body.Bytes())
			var idxDoc StudioAssetIndexSpec
			if err := json.Unmarshal(diskIdx, &idxDoc); err != nil || idxDoc.Files["index.html"] != hex.EncodeToString(htmlSum[:]) {
				t.Fatalf("index.html sha256 mismatch in asset-index.json")
			}
			idxSum := sha256.Sum256(diskIdx)
			var declDoc StudioDashboardDeclarationSpec
			if err := json.Unmarshal(diskDecl, &declDoc); err != nil || declDoc.Dashboard.ArtifactDigest != "sha256:"+hex.EncodeToString(idxSum[:]) {
				t.Fatalf("artifactDigest mismatch in dashboard-declaration.json")
			}

			// Verify registration.json strict decoding (zero unknown fields, 5-label origin, pure K8s Service mcp.service)
			var strictReg StudioRegistrationSpec
			dec := json.NewDecoder(bytes.NewReader(diskReg))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&strictReg); err != nil {
				t.Fatalf("strict registration.json decode failed: %v", err)
			}
			if !strings.HasSuffix(strictReg.Backend.Origin, ".verdantflare-app.svc.cluster.local:8080") || strictReg.MCP == nil || strings.Contains(strictReg.MCP.Service, "/") {
				t.Fatalf("invalid registration backend/mcp: %+v", strictReg)
			}
			chartStudioDir := filepath.Join("..", "..", "..", "verdantflare-market", "charts", spec.AppID, "studio")
			if st, statErr := os.Stat(chartStudioDir); statErr == nil && st.IsDir() {
				bundle, bErr := srv2.StudioBundle()
				if bErr != nil {
					t.Fatalf("StudioBundle: %v", bErr)
				}
				for name, wantBytes := range map[string][]byte{
					"registration.json":          bundle.RegistrationJSON,
					"dashboard-declaration.json": bundle.DeclarationJSON,
					"asset-index.json":           bundle.AssetIndexJSON,
				} {
					gotBytes, rErr := os.ReadFile(filepath.Join(chartStudioDir, name))
					if rErr != nil || !bytes.Equal(gotBytes, wantBytes) {
						t.Fatalf("chart studio/%s byte mismatch for %s (err=%v)", name, spec.AppID, rErr)
					}
				}
			}

			// Verify etcd v3 REST self-registration & graceful cleanup
			var mu sync.Mutex
			var authHits, grantHits, putHits, keepaliveHits, deleteHits, revokeHits int
			var putKey, putVal string
			etcdSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch r.URL.Path {
				case "/v3/auth/authenticate":
					authHits++
					_, _ = w.Write([]byte(`{"token":"etcd-jwt-tok"}`))
				case "/v3/lease/grant":
					grantHits++
					_, _ = w.Write([]byte(`{"ID":"778899","TTL":"90"}`))
				case "/v3/kv/put":
					if r.Header.Get("Authorization") != "etcd-jwt-tok" {
						w.WriteHeader(http.StatusUnauthorized)
						return
					}
					putHits++
					var body struct {
						Key   string `json:"key"`
						Value string `json:"value"`
					}
					_ = json.NewDecoder(r.Body).Decode(&body)
					kb, _ := base64.StdEncoding.DecodeString(body.Key)
					vb, _ := base64.StdEncoding.DecodeString(body.Value)
					putKey, putVal = string(kb), string(vb)
					_, _ = w.Write([]byte(`{}`))
				case "/v3/lease/keepalive":
					keepaliveHits++
					_, _ = w.Write([]byte(`{"result":{"ID":"778899","TTL":"90"}}`))
				case "/v3/kv/deleterange":
					deleteHits++
					_, _ = w.Write([]byte(`{}`))
				case "/v3/lease/revoke":
					revokeHits++
					_, _ = w.Write([]byte(`{}`))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer etcdSrv.Close()

			reg, err := NewEtcdRegistrar(EtcdRegistrarConfig{
				Endpoints:      []string{etcdSrv.URL},
				Username:       "etcd-client-" + spec.AppID,
				Password:       "secret-pass",
				AppID:          spec.AppID,
				InstallationID: "01990000-0000-7000-8000-000000000001",
				AppVersion:     srv2.EffectiveAppVersion(),
				Tools:          spec.EffectiveTools(),
				TTLSeconds:     90,
			})
			if err != nil {
				t.Fatalf("NewEtcdRegistrar: %v", err)
			}
			if err := reg.RegisterOnce(context.Background()); err != nil {
				t.Fatalf("RegisterOnce: %v", err)
			}
			if err := reg.Heartbeat(context.Background()); err != nil {
				t.Fatalf("Heartbeat: %v", err)
			}
			if err := reg.Stop(context.Background()); err != nil {
				t.Fatalf("Stop: %v", err)
			}
			if putKey != "/verdantflare/mcp/services/"+spec.AppID || authHits != 1 || grantHits != 1 || putHits != 2 || keepaliveHits != 1 || deleteHits != 1 || revokeHits != 1 {
				t.Fatalf("unexpected etcd lifecycle counts: key=%q auth=%d grant=%d put=%d keep=%d del=%d rev=%d",
					putKey, authHits, grantHits, putHits, keepaliveHits, deleteHits, revokeHits)
			}
			var etcdDoc EtcdServiceRegistration
			if err := json.Unmarshal([]byte(putVal), &etcdDoc); err != nil || etcdDoc.AppID != spec.AppID || etcdDoc.InstallationID != "01990000-0000-7000-8000-000000000001" || len(etcdDoc.Tools) == 0 {
				t.Fatalf("invalid etcd registration payload: %s err=%v", putVal, err)
			}
		})
	}
}

type fakeRuntimeJobs struct {
	mu      sync.Mutex
	stopped bool
	maxConc int
	jobs    []struct {
		name   string
		status string
	}
	concurrRejects int
}

func (f *fakeRuntimeJobs) Forward(_ context.Context, method, subPath string, body []byte) (int, []byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if method == http.MethodPost && subPath == "warm" {
		if f.stopped {
			return http.StatusConflict, []byte(`{"error_code":"APP_STOPPED"}`), nil
		}
		return http.StatusConflict, []byte(`{"error_code":"LEASE_REQUIRED"}`), nil
	}
	if method == http.MethodGet && subPath == "jobs" {
		items := make([]map[string]any, 0, len(f.jobs))
		for _, j := range f.jobs {
			items = append(items, map[string]any{"name": j.name, "status": j.status})
		}
		raw, _ := json.Marshal(map[string]any{"items": items})
		return http.StatusOK, raw, nil
	}
	if method == http.MethodPost && subPath == "jobs" {
		if f.stopped {
			return http.StatusConflict, []byte(`{"error_code":"APP_STOPPED"}`), nil
		}
		var req struct {
			TaskID         string         `json:"taskId"`
			Template       string         `json:"template"`
			TemplateDigest string         `json:"templateDigest"`
			Params         map[string]any `json:"params"`
		}
		if err := json.Unmarshal(body, &req); err != nil || req.Template != "retouch" || !strings.HasPrefix(req.TemplateDigest, "sha256:") {
			return http.StatusBadRequest, []byte(`{"error_code":"TEMPLATE_PARAM_REJECTED"}`), nil
		}
		active := 0
		jobName := deterministicJobName("photocraft", req.TaskID)
		for _, j := range f.jobs {
			if j.name == jobName {
				raw, _ := json.Marshal(map[string]any{"name": j.name, "status": j.status})
				return http.StatusOK, raw, nil
			}
			if j.status == "active" {
				active++
			}
		}
		if active >= f.maxConc {
			f.concurrRejects++
			return http.StatusConflict, []byte(`{"error_code":"CONCURRENCY_EXCEEDED","message":"template max concurrency reached"}`), nil
		}
		f.jobs = append(f.jobs, struct {
			name   string
			status string
		}{name: jobName, status: "active"})
		raw, _ := json.Marshal(map[string]any{"name": jobName, "status": "active"})
		return http.StatusCreated, raw, nil
	}
	return http.StatusNotFound, []byte(`{"error_code":"NOT_FOUND"}`), nil
}

func (f *fakeRuntimeJobs) markJobSucceeded(jobName string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for i := range f.jobs {
		if f.jobs[i].name == jobName {
			f.jobs[i].status = "succeeded"
		}
	}
}

func TestPhotoCraftACLQueueConcurrencySplitSliderAndD2StopDrain(t *testing.T) {
	db := &fakePGDB{}
	store, err := NewPostgresTaskStore(context.Background(), db, "app_photocraft")
	if err != nil {
		t.Fatalf("NewPostgresTaskStore: %v", err)
	}

	// Fake app-project ACL endpoint: only org-ok + prj-xie + file-xie is authorized
	projSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Organization-Id") != "org-ok" {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		var body struct {
			ProjectID string `json:"project_id"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body.ProjectID != "prj-xie" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = w.Write([]byte(`{"project_id":"prj-xie","revision_id":"rev-xie-1","manifest":{"files":[{"file_id":"file-xie","path":"xie/portrait.png","content_ref":{"store_id":"s1","artifact_id":"art-xie-1","version_id":"00000000-0000-7000-8000-000000000001"}}]}}`))
	}))
	defer projSrv.Close()

	// Fake upstream photocraft-mcp-server
	var upMu sync.Mutex
	upSeq := 0
	upOps := map[string]map[string]any{}
	retryOnce, replayed := false, false
	upSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var rpc struct {
			ID     any `json:"id"`
			Params struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&rpc)
		upMu.Lock()
		defer upMu.Unlock()
		if rpc.Params.Name == "photocraft.operation.get" {
			opID, _ := rpc.Params.Arguments["operation_id"].(string)
			doc := upOps[opID]
			if retryOnce {
				retryOnce = false
				doc = map[string]any{"operation_id": opID, "state": "retryable"}
			}
			raw, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "result": map[string]any{"structuredContent": doc, "isError": false}})
			_, _ = w.Write(raw)
			return
		}
		if upSeq == 1 && rpc.Params.Arguments["idempotency_key"] == "k-c1" {
			replayed = true
			_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "result": map[string]any{"operation_id": "op_test_1", "state": "running"}})
			return
		}
		upSeq++
		opID := "op_test_" + string(rune('0'+upSeq))
		revID := "rev-out-" + string(rune('0'+upSeq))
		upOps[opID] = map[string]any{
			"operation_id": opID,
			"state":        "completed",
			"result": map[string]any{
				"project_id":         "prj-xie",
				"new_revision_id":    revID,
				"artifacts":          map[string]any{"png": map[string]any{"artifact_id": "vfa1_00000000-0000-7000-8000-000000000002"}},
				"input_preview_url":  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
				"output_preview_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
			},
		}
		raw, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "result": map[string]any{"operation_id": opID, "state": "queued"}})
		_, _ = w.Write(raw)
	}))
	defer upSrv.Close()

	rt := &fakeRuntimeJobs{maxConc: 1}
	stopGate := &RuntimeStopGate{Runtime: rt, TTL: 1 * time.Millisecond}

	srv := NewServer(PhotoCraftSpec())
	srv.Store = store
	srv.Runtime = rt
	srv.IsStopped = stopGate.IsStopped
	srv.ProjectACL = &AppProjectACLClient{BaseURL: projSrv.URL, ServiceToken: "proj-tok"}
	srv.UpstreamMCPURL = upSrv.URL
	srv.UpstreamMCPToken = "int-tok"

	// 1. Unauthorized org & nonexistent project rejected BEFORE inserting any PG row!
	badCall := `{"jsonrpc":"2.0","id":"acl-1","method":"tools/call","params":{"name":"photocraft.portrait_retouch","arguments":{"project_id":"prj-xie","source_revision_id":"rev-xie-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","idempotency_key":"k-acl-1"}}}`
	reqDeny := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(badCall))
	reqDeny.Header.Set("X-User-Id", "u1")
	reqDeny.Header.Set("X-Organization-Id", "org-wrong")
	wDeny := httptest.NewRecorder()
	srv.ServeHTTP(wDeny, reqDeny)
	if wDeny.Code != http.StatusForbidden || strings.Contains(wDeny.Body.String(), `"error":{`) && !strings.Contains(wDeny.Body.String(), `"structuredContent"`) {
		t.Fatalf("expected 403 CallToolResult error, got %d %s", wDeny.Code, wDeny.Body.String())
	}
	if len(db.rows) != 0 {
		t.Fatalf("ACL rejection must insert 0 PG rows, found %d", len(db.rows))
	}

	// 2. Submit 2 concurrent tasks (> maxConcurrency=1): Task 1 runs, Task 2 hits 409 CONCURRENCY_EXCEEDED and stays queued!
	call1 := `{"jsonrpc":"2.0","id":"c-1","method":"tools/call","params":{"name":"photocraft.portrait_retouch","arguments":{"project_id":"prj-xie","source_revision_id":"rev-xie-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","idempotency_key":"k-c1"}}}`
	call2 := `{"jsonrpc":"2.0","id":"c-2","method":"tools/call","params":{"name":"photocraft.color_grade","arguments":{"project_id":"prj-xie","source_revision_id":"rev-xie-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","idempotency_key":"k-c2"}}}`
	submitMCP := func(body string) map[string]any {
		req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(body))
		req.Header.Set("X-User-Id", "u1")
		req.Header.Set("X-Organization-Id", "org-ok")
		w := httptest.NewRecorder()
		srv.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("submit failed: %d %s", w.Code, w.Body.String())
		}
		var env map[string]any
		_ = json.Unmarshal(w.Body.Bytes(), &env)
		if _, hasTopErr := env["error"]; hasTopErr {
			t.Fatalf("MCP tools/call must never emit top-level JSON-RPC error: %s", w.Body.String())
		}
		res := env["result"].(map[string]any)
		return res["structuredContent"].(map[string]any)
	}
	sc1 := submitMCP(call1)
	sc2 := submitMCP(call2)
	task1ID := sc1["task_id"].(string)
	task2ID := sc2["task_id"].(string)
	if sc1["status"] != "running" {
		t.Fatalf("expected task1 running, got %v", sc1)
	}
	if sc2["status"] != "queued" || rt.concurrRejects == 0 {
		t.Fatalf("expected task2 to stay queued on 409 CONCURRENCY_EXCEEDED, got status=%v rejects=%d", sc2["status"], rt.concurrRejects)
	}

	// A retryable upstream commit must reuse the same key and operation, without a second job.
	upMu.Lock()
	retryOnce = true
	upMu.Unlock()
	srv.StepQueue(context.Background())
	upMu.Lock()
	if !replayed || upSeq != 1 {
		t.Errorf("expected one upstream edit and one resume, got %d edits", upSeq)
	}
	upMu.Unlock()
	// 3. Complete Job 1 and dispatch Task 2 without forwarding inline previews.
	rt.markJobSucceeded(deterministicJobName("photocraft", task1ID))
	srv.StepQueue(context.Background())

	wGet1 := httptest.NewRecorder()
	reqGet1 := httptest.NewRequest(http.MethodGet, "/api/v1/tasks/"+task1ID, nil)
	reqGet1.Header.Set("X-User-Id", "u1")
	reqGet1.Header.Set("X-Organization-Id", "org-ok")
	srv.ServeHTTP(wGet1, reqGet1)
	var rec1 TaskRecord
	_ = json.Unmarshal(wGet1.Body.Bytes(), &rec1)
	if rec1.Status != "succeeded" || rec1.InputPreviewURL != "" || rec1.OutputPreviewURL != "" || strings.Contains(wGet1.Body.String(), "data:image/") {
		t.Fatalf("task1 expected success without inline previews, got %+v", rec1)
	}

	rec2Mid, _, _ := srv.getTask(context.Background(), "org-ok", task2ID)
	if rec2Mid.Status != "running" {
		t.Fatalf("expected task2 auto-dispatched to running after task1 finished, got %s", rec2Mid.Status)
	}

	// 4. Test D2 stop drain: enqueue Task 3 (stays queued behind Task 2), then stop app -> Task 3 immediately fails APP_STOPPED, while running Task 2 completes!
	call3 := `{"jsonrpc":"2.0","id":"c-3","method":"tools/call","params":{"name":"photocraft.export_review","arguments":{"project_id":"prj-xie","source_revision_id":"rev-xie-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","idempotency_key":"k-c3"}}}`
	sc3 := submitMCP(call3)
	task3ID := sc3["task_id"].(string)
	if sc3["status"] != "queued" {
		t.Fatalf("expected task3 queued behind task2, got %v", sc3["status"])
	}

	rt.mu.Lock()
	rt.stopped = true
	rt.mu.Unlock()
	time.Sleep(3 * time.Millisecond)

	rt.markJobSucceeded(deterministicJobName("photocraft", task2ID))
	srv.StepQueue(context.Background())

	rec3End, _, _ := srv.getTask(context.Background(), "org-ok", task3ID)
	rec2End, _, _ := srv.getTask(context.Background(), "org-ok", task2ID)
	if rec3End.Status != "failed" || rec3End.Result["error_code"] != "APP_STOPPED" {
		t.Fatalf("expected queued task3 to fail immediately with APP_STOPPED on D2 stop, got %+v", rec3End)
	}
	if rec2End.Status != "succeeded" {
		t.Fatalf("expected in-flight running task2 to finish succeeded during D2 stop drain, got %+v", rec2End)
	}
}

func TestPhotoCraftSinglePodRetouchTemplateDigestAndLoopbackInspect(t *testing.T) {
	retouchPath := filepath.Join("..", "..", "..", "verdantflare-market", "charts", "photocraft", "operator", "job-templates", "retouch.json")
	raw, err := os.ReadFile(retouchPath)
	if err != nil {
		t.Fatalf("read retouch.json: %v", err)
	}
	var manifest JobTemplateManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatalf("unmarshal retouch.json: %v", err)
	}
	if manifest.TTLSecondsAfterFinished != 300 {
		t.Fatalf("expected ttlSecondsAfterFinished=300, got %d", manifest.TTLSecondsAfterFinished)
	}
	gotDigest, err := ComputeJobTemplateDigest(raw)
	if err != nil {
		t.Fatalf("ComputeJobTemplateDigest: %v", err)
	}
	wantDefault := DefaultRetouchTemplateDigest("")
	wantExplicit := DefaultRetouchTemplateDigest(manifest.Image)
	if gotDigest != wantDefault || gotDigest != wantExplicit {
		t.Fatalf("retouch.json digest mismatch: file=%s default=%s explicit=%s", gotDigest, wantDefault, wantExplicit)
	}

	// Verify 127.0.0.1 loopback MCP forwarding for synchronous photocraft.document.inspect
	loopbackEngine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/mcp" || r.Header.Get("Authorization") != "Bearer loop-tok" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":"ins-1","result":{"structuredContent":{"project_id":"prj-1","source_revision_id":"rev-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","layers":[{"name":"Background"},{"name":"SkinLowFreqEven"}]},"isError":false}}`))
	}))
	defer loopbackEngine.Close()
	if !strings.HasPrefix(loopbackEngine.URL, "http://127.0.0.1:") {
		t.Fatalf("expected 127.0.0.1 loopback test server, got %s", loopbackEngine.URL)
	}

	srv := NewServer(PhotoCraftSpec())
	srv.UpstreamMCPURL = loopbackEngine.URL + "/mcp"
	srv.UpstreamMCPToken = "loop-tok"

	inspectBody := `{"jsonrpc":"2.0","id":"ins-1","method":"tools/call","params":{"name":"photocraft.document.inspect","arguments":{"project_id":"prj-1","source_revision_id":"rev-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001"}}}`
	req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(inspectBody))
	req.Header.Set("X-User-Id", "u1")
	req.Header.Set("X-Organization-Id", "org-1")
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "SkinLowFreqEven") {
		t.Fatalf("loopback document.inspect failed: %d %s", w.Code, w.Body.String())
	}
}

func TestProjectTaskReceiptFiltersHistoricalMedia(t *testing.T) {
	const id = "vfa1_00000000-0000-7000-8000-000000000002"
	rec := TaskRecord{InputPreviewURL: "legacy", Params: map[string]any{"source_artifact_id": "legacy"}, Result: map[string]any{
		"output_preview_url": "legacy", "artifacts": map[string]any{
			"png": map[string]any{"artifact_id": id, "filename": "legacy", "content_ref": "legacy", "bytes": 23},
			"psd": map[string]any{"artifact_id": "legacy"}},
		"provenance": map[string]any{"source_file_id": "legacy"}}}
	original := rec
	projectTaskReceipt(&rec)
	raw, _ := json.Marshal(rec)
	if strings.Contains(string(raw), "legacy") || !strings.Contains(string(raw), id) || !strings.Contains(string(raw), `"bytes":23`) || original.Result["output_preview_url"] != "legacy" {
		t.Fatal(string(raw))
	}
}
