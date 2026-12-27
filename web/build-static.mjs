// Version en ligne, sans serveur Python : les résultats de docs/resultats sont copiés dans le site.
import { execSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";

const folder = new URL("../docs/resultats/", import.meta.url);
const results = Object.fromEntries(
  readdirSync(folder).filter((f) => f.endsWith(".json"))
    .map((f) => [f.slice(0, -5), JSON.parse(readFileSync(new URL(f, folder), "utf8"))]),
);
mkdirSync(new URL("public/", import.meta.url), { recursive: true });
writeFileSync(new URL("public/resultats.json", import.meta.url), JSON.stringify({ models: {}, results }));
execSync("npx next build", { stdio: "inherit", env: { ...process.env, NEXT_PUBLIC_STATIC: "1" } });
