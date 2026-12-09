package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-photocraft/internal/operatorcontrol"
)

func newPhotoCraftControlServer() *operatorcontrol.Server {
	spec := operatorcontrol.PhotoCraftSpec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	if rt := operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID); rt != nil {
		srv.Runtime = rt
		stopGate := &operatorcontrol.RuntimeStopGate{Runtime: rt}
		srv.IsStopped = stopGate.IsStopped
	}
	if acl := operatorcontrol.NewAppProjectACLClientFromEnv(os.Getenv); acl != nil {
		srv.ProjectACL = acl
	}
	srv.UpstreamMCPURL = os.Getenv("PHOTOCRAFT_ENGINE_MCP_URL")
	srv.UpstreamMCPToken = os.Getenv("PHOTOCRAFT_INTERNAL_TOKEN")
	return srv
}

func main() {
	operatorcontrol.RunMain(newPhotoCraftControlServer())
}
