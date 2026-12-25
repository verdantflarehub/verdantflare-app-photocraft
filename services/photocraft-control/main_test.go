package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestPhotoCraftControlToolsDashboardAndOnDemandJobMonitor(t *testing.T) {
	stopped := false
	srv := newPhotoCraftControlServer()
	srv.IsStopped = func(context.Context) bool { return stopped }

	// 1. Embedded Dashboard has dual tabs + on-demand-job controls + image A/B comparison
	wDash := httptest.NewRecorder()
	srv.ServeHTTP(wDash, httptest.NewRequest(http.MethodGet, "/", nil))
	dash := wDash.Body.String()
	for _, must := range []string{
		"任务列表",
		"引擎监控",
		"图像精修分屏对比",
		`id="compare-stage"`,
		`id="compareSlider"`,
		`type="range" min="0" max="100" value="50"`,
		`dashboardHost?.ready?.()`,
		`props?.appSDK`,
		"<th>名称</th><th>状态</th><th>资源</th><th>运行时长</th>",
		"↻",
		"每页 10 条",
	} {
		if !strings.Contains(dash, must) {
			t.Fatalf("photocraft dashboard missing %q", must)
		}
	}

	// 2. tools/list exposes all 8 photocraft.* tools
	wList := httptest.NewRecorder()
	srv.ServeHTTP(wList, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if wList.Code != http.StatusOK {
		t.Fatalf("tools/list failed: %d %s", wList.Code, wList.Body.String())
	}
	for _, tool := range []string{
		"photocraft.document.inspect",
		"photocraft.operation.get",
		"photocraft.portrait_retouch",
		"photocraft.color_grade",
		"photocraft.apply_sfx_makeup",
		"photocraft.add_atmosphere",
		"photocraft.composite_patch",
		"photocraft.export_review",
		"photocraft.budget",
	} {
		if !strings.Contains(wList.Body.String(), `"`+tool+`"`) {
			t.Fatalf("tools/list missing %s: %s", tool, wList.Body.String())
		}
	}

	// 3. Submit async portrait_retouch + query via photocraft.operation.get
	callBody := `{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"photocraft.portrait_retouch","arguments":{"project_id":"prj-pc-1","source_revision_id":"rev-1","source_artifact_id":"vfa1_00000000-0000-7000-8000-000000000001","idempotency_key":"idem-pc-1","strength":"medium"}}}`
	req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(callBody))
	req.Header.Set("X-User-Id", "u1")
	req.Header.Set("X-Organization-Id", "org-1")
	wCall := httptest.NewRecorder()
	srv.ServeHTTP(wCall, req)
	if wCall.Code != http.StatusOK || !strings.Contains(wCall.Body.String(), `"operation_id"`) {
		t.Fatalf("portrait_retouch failed: %d %s", wCall.Code, wCall.Body.String())
	}

	// 4. Stop gate returns 409 APP_STOPPED
	stopped = true
	reqStop := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(callBody))
	reqStop.Header.Set("X-User-Id", "u1")
	reqStop.Header.Set("X-Organization-Id", "org-1")
	wStop := httptest.NewRecorder()
	srv.ServeHTTP(wStop, reqStop)
	if wStop.Code != http.StatusConflict || !strings.Contains(wStop.Body.String(), "APP_STOPPED") {
		t.Fatalf("expected 409 APP_STOPPED, got %d %s", wStop.Code, wStop.Body.String())
	}
}
