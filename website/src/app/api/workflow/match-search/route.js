import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

export async function POST(request) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  try {
    return await forwardJson(await fetch(backendUrl("/workflow/match-search"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
      cache: "no-store",
    }));
  } catch {
    return Response.json({ detail: "The app did not answer. Start it and try again." }, { status: 503 });
  }
}
