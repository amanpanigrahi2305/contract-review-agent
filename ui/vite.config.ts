import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, API calls go to FastAPI on :8000. In production FastAPI serves ui/dist itself.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/contracts": api,
      "/review": api,
      "/export.csv": api,
      "/health": api,
    },
  },
});
