"use client";

import { useCallback, useState } from "react";

function message(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown; error?: { code?: string } } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (status === 422) return "Le texte est vide ou trop long (50 000 caractères au maximum).";
  return "Le serveur Python ne répond pas. Lancez-le avec : python run_api.py";
}

export async function call<T>(path: string, body?: unknown): Promise<T> {
  const form = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(`/api/course/${path}`, {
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
