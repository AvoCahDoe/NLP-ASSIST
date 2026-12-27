"use client";

import { useCallback, useState } from "react";

/** Site en ligne, sans serveur Python : seuls les résultats enregistrés sont disponibles. */
export const STATIC = process.env.NEXT_PUBLIC_STATIC === "1";
export const REPO = "https://github.com/AvoCahDoe/NLP-ASSIST/tree/AvoCahDoe/analyze-project-overview";

function message(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown; error?: { code?: string } } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (status === 422) return "Le texte est vide ou trop long (50 000 caractères au maximum).";
  return "Le serveur Python ne répond pas. Lancez-le avec : python run_api.py";
}

export async function call<T>(path: string, body?: unknown): Promise<T> {
  if (STATIC && path !== "status") {
    throw new Error("Ce calcul demande le serveur Python : il fonctionne dans la version installée sur un ordinateur, pas sur ce site.");
  }
  const form = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(STATIC ? "/resultats.json" : `/api/course/${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined || form ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : form ? body : JSON.stringify(body),
    });
  } catch {
    throw new Error(message(0, null));
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(message(response.status, data));
  return data as T;
}

/** Lance un appel et garde son résultat, son erreur et son état. */
export function useCall<T>() {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = useCallback(async (path: string, body?: unknown) => {
    setBusy(true);
    setError(null);
    try {
      const result = await call<T>(path, body);
      setData(result);
      return result;
    } catch (e) {
      setData(null);
      setError((e as Error).message);
      return null;
    } finally {
      setBusy(false);
    }
  }, []);
  return { data, error, busy, run };
}
