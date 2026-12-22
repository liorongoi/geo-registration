import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The coordinator serves the built app under /app/ (src/georeg/coordinator/web.py).
// `npm run dev` proxies the API to a coordinator on this machine.
const api = "http://127.0.0.1:8000";
const routes = [
  "/jobs",
  "/missions",
  "/storage",
  "/settings",
  "/gcp-library",
  "/audit",
  "/health",
  "/footprints",
  "/web-config",
  "/aois",
  "/connections",
  "/connection-layers",
  "/reference-folder",
];

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  build: {
    outDir: "../src/georeg/coordinator/static",
    emptyOutDir: true,
    // No inline scripts or styles: the page's policy allows only its own files.
    assetsInlineLimit: 0,
    // OpenLayers is most of the bundle; the app is served on the local network.
    chunkSizeWarningLimit: 1000,
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: Object.fromEntries(routes.map((r) => [r, { target: api }])),
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["src/test-setup.ts"],
  },
});
