import { backendUrl, forwardJson, refuseUnlessJson } from "../../_utils.js";

// Cutting the clip of a missed kill takes some seconds on a slow computer.
const DEADLINE_MS = 90_000;

/** Pass a request on, and say in plain words when it is not known whether the app did it. */
export async function forwardReading(request, path, { failed, unsure }) {
  const refused = refuseUnlessJson(request);
  if (refused) return refused;
  let body;
  try {
    body = JSON.stringify(await request.json());
  } catch {
    return Response.json({ detail: failed }, { status: 400 });
  }
  const deadline = AbortSignal.timeout(DEADLINE_MS);
  try {
    // Not tied to the page: the app finishes a correction that it began, also when the page is closed.
    const response = await fetch(backendUrl(path), {
      method: "POST", headers: { "Content-Type": "application/json" }, body, cache: "no-store", signal: deadline,
    });
    if (response.status >= 500) return Response.json({ detail: failed }, { status: response.status });
    return await forwardJson(response);
  } catch (error) {
    if (error?.cause?.code === "ECONNREFUSED") {
      return Response.json({ detail: `${failed} Check that the app is running.` }, { status: 503 });
    }
    return Response.json({ detail: unsure }, { status: deadline.aborted ? 504 : 503 });
  }
}
