import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/diseases": "http://127.0.0.1:8000",
      "/predict": "http://127.0.0.1:8000",
      "/registry": "http://127.0.0.1:8000",
      "/metrics": "http://127.0.0.1:8000",
      "/monitoring": "http://127.0.0.1:8000",
      "/docs": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
    },
  },
});
