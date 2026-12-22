import { backendUrl, forwardJson, refuseUnlessJson } from "../../../_utils.js";

export async function POST(request) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  try {
    return await forwardJson(await fetch(backendUrl("/workflow/official-data/key"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
      cache: "no-store",
    }));
  } catch {
    // The error could repeat what was sent, so it goes nowhere.
    return Response.json({ detail: "The key was not saved. Start the local analyzer and try again." }, { status: 503 });
  }
}
