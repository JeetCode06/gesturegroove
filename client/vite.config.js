import { defineConfig } from "vite";

const API = "http://127.0.0.1:8000";

export default defineConfig({
  server: { proxy: { "/api": API, "/predict": API, "/control": API } },
});
