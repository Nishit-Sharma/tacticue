import path from "path";

export function repoPath(rel) {
  return path.resolve(process.cwd(), "..", rel);
}

export function resolveDir(envVar, fallback) {
  const p = process.env[envVar] || fallback;
  return path.resolve(p);
}

export function resolveWithinRoot(root, ...segments) {
  const trustedRoot = path.resolve(root);
  for (const segment of segments) {
    if (
      typeof segment !== "string" ||
      !segment ||
      segment.includes("\0") ||
      segment.includes("/") ||
      segment.includes("\\") ||
      path.isAbsolute(segment) ||
      segment === "." ||
      segment === ".."
    ) {
      return null;
    }
  }
  const candidate = path.resolve(trustedRoot, ...segments);
  const relative = path.relative(trustedRoot, candidate);
  return relative === "" || (!relative.startsWith(`..${path.sep}`) && relative !== ".." && !path.isAbsolute(relative))
    ? candidate
    : null;
}

export function backendUrl(pathname) {
  const base = process.env.BACKEND_URL || process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
  return `${base.replace(/\/$/, "")}${pathname}`;
}

/**
 * Refuse a request that is not application/json, or return null. A page on another website can send a form or plain
 * text here without the browser asking first, but not JSON.
 */
export function refuseUnlessJson(request) {
  const type = request.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
  return type === "application/json" ? null : Response.json({ detail: "Send this request as application/json" }, { status: 415 });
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


