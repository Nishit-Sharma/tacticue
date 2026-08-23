import { backendUrl, forwardJson } from "../../../_utils";

const SHA256 = /^[0-9a-f]{64}$/;

export async function GET(_request, { params }) {
  try {
    const { sha256 } = await params;
    if (!SHA256.test(sha256)) {
      return Response.json({ detail: "Evidence artifact not found" }, { status: 404 });
    }
    const response = await fetch(backendUrl(`/workflow/evidence/${sha256}`), {
      cache: "no-store",
    });
    if (!response.ok) return forwardJson(response);
    return new Response(response.body, {
      status: response.status,
      headers: {
        "Cache-Control": response.headers.get("cache-control") || "private, no-store",
        "Content-Type": response.headers.get("content-type") || "application/octet-stream",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return Response.json(
      { detail: "Unable to load evidence. Check the local analyzer and try again." },
      { status: 503 },
    );
  }
}
