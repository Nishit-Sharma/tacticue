import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

export async function GET(request) {
  const deadline = AbortSignal.timeout(15000);
  try {
    const limit = new URL(request.url).searchParams.get("limit");
    return await forwardJson(await fetch(backendUrl(`/workflow/batches${limit ? `?limit=${encodeURIComponent(limit)}` : ""}`), {
      cache: "no-store",
      signal: AbortSignal.any([request.signal, deadline]),
    }));
  } catch {
    return deadline.aborted
      ? Response.json({ detail: "The analyzer on this computer took too long to list your batches." }, { status: 504 })
      : Response.json({ detail: "The analyzer on this computer is not running, so your batches cannot be listed. Start it, then try again." }, { status: 503 });
  }
}

export async function POST(request) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  try {
    const response = await fetch(backendUrl("/workflow/batches"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(await request.json()),
      cache: "no-store",
    });
    return forwardJson(response);
  } catch {
    return Response.json(
      { detail: "Unable to reach the local analyzer. Start the FastAPI service and try again." },
      { status: 503 },
    );
  }
}
