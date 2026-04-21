/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    host: true,
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:5000",
        changeOrigin: true,
      },
      "/socket.io": {
        target: "http://localhost:5000",
        // Keep ws:true so production-like behaviour is preserved.
        // On Windows dev, Werkzeug can't complete the WS upgrade so
        // the underlying socket gets torn down and node's http-proxy
        // logs `write ECONNABORTED`. It's harmless (the client falls
        // back to long-polling automatically), so we swallow it below
        // to keep the terminal readable.
        ws: true,
        changeOrigin: true,
        configure: (proxy) => {
          const ignore = (err: NodeJS.ErrnoException) => {
            const code = err?.code ?? "";
            if (
              code === "ECONNABORTED" ||
              code === "ECONNRESET" ||
              code === "EPIPE"
            ) {
              return; // benign teardown during WS upgrade failure
            }
            // eslint-disable-next-line no-console
            console.error("[socket.io proxy]", err);
          };
          proxy.on("error", ignore);
          proxy.on("proxyReqWs", (_req, _socket) => {
            _socket.on("error", ignore);
          });
          proxy.on("econnreset", ignore);
        },
      },
    },
  },
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
  },
});
