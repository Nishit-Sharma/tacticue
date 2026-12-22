import { backendUrl, forwardJson } from "../../../_utils.js";

export async function GET() {
  try {
    return await forwardJson(await fetch(backendUrl("/workflow/official-data/credit"), { cache: "no-store" }));
  } catch {
    return Response.json({ detail: "Unable to reach the local analyzer." }, { status: 503 });
  }
}
