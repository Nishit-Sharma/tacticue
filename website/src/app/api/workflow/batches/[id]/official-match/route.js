import { backendUrl, forwardJson } from "../../../../_utils.js";

export async function POST(request, { params }) {
  try {
    const { id } = await params;
    return await forwardJson(await fetch(backendUrl(`/workflow/batches/${encodeURIComponent(id)}/official-match`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
      cache: "no-store",
    }));
  } catch {
    return Response.json({ detail: "The match was not saved. Start the local analyzer and try again." }, { status: 503 });
  }
}
