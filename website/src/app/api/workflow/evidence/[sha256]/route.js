import { backendUrl, forwardJson } from "../../../_utils.js";

const SHA256 = /^[0-9a-f]{64}$/;

export async function GET(request, { params }) {
  try {
    const { sha256 } = await params;
    if (!SHA256.test(sha256)) {
      return Response.json({ detail: "Evidence artifact not found" }, { status: 404 });
    }
    const range = request.headers.get("range");
    const response = await fetch(backendUrl(`/workflow/evidence/${sha256}`), {
      cache: "no-store",
      headers: range ? { Range: range } : {},
    });
    if (!response.ok && response.status !== 416) return forwardJson(response);
    const headers = new Headers({
      "Cache-Control": response.headers.get("cache-control") || "private, no-store",
      "Content-Type": response.headers.get("content-type") || "application/octet-stream",
      "X-Content-Type-Options": "nosniff",
    });
    for (const name of ["accept-ranges", "content-range", "content-length"]) {
      const value = response.headers.get(name);
      if (value) headers.set(name, value);
    }
    return new Response(response.body, {
      status: response.status,
      headers,
    });
  } catch {
    return Response.json(
      { detail: "Unable to load evidence. Check the local analyzer and try again." },
      { status: 503 },
    );
  }
}
