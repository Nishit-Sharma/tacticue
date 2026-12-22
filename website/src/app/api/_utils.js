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


