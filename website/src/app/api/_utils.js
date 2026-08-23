import path from "path";

export function repoPath(rel) {
  return path.resolve(process.cwd(), "..", rel);
}

export function resolveDir(envVar, fallback) {
  const p = process.env[envVar] || fallback;
  return path.resolve(p);
}

export function backendUrl(pathname) {
  const base = process.env.BACKEND_URL || process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
  return `${base.replace(/\/$/, "")}${pathname}`;
}

export async function forwardJson(response) {
  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch {
    payload = { detail: text || "The local analyzer returned an invalid response" };
  }
  return Response.json(payload, { status: response.status });
}


