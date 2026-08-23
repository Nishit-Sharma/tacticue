import { backendUrl, forwardJson } from "../../../_utils";

export async function GET(_request, { params }) {
  try {
    const { id } = await params;
    const response = await fetch(backendUrl(`/workflow/batches/${encodeURIComponent(id)}`), {
      cache: "no-store",
    });
    return forwardJson(response);
  } catch {
    return Response.json(
      { detail: "Unable to refresh batch progress. Check the local analyzer and try again." },
      { status: 503 },
    );
  }
}
