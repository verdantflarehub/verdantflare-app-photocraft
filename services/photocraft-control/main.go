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
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	srv.UpstreamMCPURL = os.Getenv("PHOTOCRAFT_ENGINE_MCP_URL")
	srv.UpstreamMCPToken = os.Getenv("PHOTOCRAFT_INTERNAL_TOKEN")
	return srv
}

func main() {
	operatorcontrol.RunMain(newPhotoCraftControlServer())
}
