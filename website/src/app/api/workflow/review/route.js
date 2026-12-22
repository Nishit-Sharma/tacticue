import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

export async function GET(request) {
  try {
    const mapGameId = new URL(request.url).searchParams.get("map_game_id");
    const query = mapGameId ? `?map_game_id=${encodeURIComponent(mapGameId)}` : "";
    return forwardJson(await fetch(backendUrl(`/workflow/review${query}`), { cache: "no-store" }));
  } catch {
    return Response.json(
      { detail: "The list could not be loaded. Check that the app is running and try again." },
      { status: 503 },
    );
  }
}

export async function POST(request) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  try {
    return forwardJson(await fetch(backendUrl("/workflow/review/corrections"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(await request.json()),
      cache: "no-store",
    }));
  } catch {
    return Response.json(
      { detail: "The correction could not be saved. Check that the app is running and try again." },
      { status: 503 },
    );
  }
}
