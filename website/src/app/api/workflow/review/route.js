import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

export async function GET(request) {
  try {
    const mapGameId = new URL(request.url).searchParams.get("map_game_id");
    const query = mapGameId ? `?map_game_id=${encodeURIComponent(mapGameId)}` : "";
    return forwardJson(await fetch(backendUrl(`/workflow/review${query}`), { cache: "no-store" }));
  } catch {
    return Response.json(
      { detail: "Unable to load the review queue. Check the local analyzer and try again." },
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
      { detail: "Unable to save the correction. Check the local analyzer and try again." },
      { status: 503 },
    );
  }
}
