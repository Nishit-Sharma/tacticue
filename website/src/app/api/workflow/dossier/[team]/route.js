import { backendUrl, forwardJson } from "../../../_utils.js";

export async function GET(request, { params }) {
  try {
    const { team } = await params;
    const metaWindow = new URL(request.url).searchParams.get("meta_window_id") || "";
    const url = backendUrl(
      `/workflow/dossiers/${encodeURIComponent(team)}?meta_window_id=${encodeURIComponent(metaWindow)}`,
    );
    return forwardJson(await fetch(url, { cache: "no-store" }));
  } catch {
    return Response.json(
      { detail: "Unable to load the dossier. Check the local analyzer and try again." },
      { status: 503 },
    );
  }
}
