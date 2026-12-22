import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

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
