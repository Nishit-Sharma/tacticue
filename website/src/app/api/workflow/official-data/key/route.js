import { backendUrl, forwardJson, refuseUnlessJson } from "../../../_utils.js";

export async function DELETE(request) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  try {
    return await forwardJson(await fetch(backendUrl("/workflow/official-data/key"), {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
    }));
  } catch {
    return Response.json({ detail: "The analyzer did not answer, so the key may still be saved. Start the local analyzer and try again." }, { status: 503 });
  }
}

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
    return Response.json({ detail: "The analyzer did not answer, so the key may not have been saved. Start the local analyzer and reload this page." }, { status: 503 });
  }
}
