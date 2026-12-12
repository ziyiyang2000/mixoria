import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "./",
  build: { outDir: "dist", emptyOutDir: true },
  test: {
    include: ["test/**/*.test.ts"],
    coverage: { provider: "v8", include: ["src/moe/**", "src/nn/**", "src/lm/**"] },
  },
});
