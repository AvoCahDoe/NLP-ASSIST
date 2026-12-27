import type { NextConfig } from "next";

const API = process.env.API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  experimental: {
    proxyClientMaxBodySize: "60mb", // un peu plus que la limite de 50 Mo de l'API ; 10 Mo par défaut
    proxyTimeout: 120_000, // le premier appel charge les modèles
  },
  // Le navigateur ne parle qu'à Next.js, qui transmet au backend Python.
  rewrites() {
    return [{ source: "/api/course/:path*", destination: `${API}/api/course/:path*` }];
  },
};

// Site en ligne : des fichiers simples, sans serveur (voir build-static.mjs).
const staticConfig: NextConfig = { output: "export", trailingSlash: true };

export default process.env.NEXT_PUBLIC_STATIC ? staticConfig : nextConfig;
