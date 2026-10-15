import { backendUrl, forwardJson } from "../../../_utils.js";

export async function GET(request, { params }) {
  const controller = new AbortController();
  let timedOut = false;
  const abort = () => controller.abort();
  request.signal.addEventListener("abort", abort, { once: true });
  if (request.signal.aborted) abort();
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 15000);
  try {
    const { id } = await params;
    const response = await fetch(backendUrl(`/workflow/batches/${encodeURIComponent(id)}`), {
      cache: "no-store",
      signal: controller.signal,
    });
    return await forwardJson(response);
  } catch {
    return Response.json(
      { detail: timedOut ? "Batch progress timed out. Retry the local analyzer." : "Unable to refresh batch progress. Check the local analyzer and try again." },
      { status: timedOut ? 504 : 503 },
    );
  } finally {
    clearTimeout(timeout);
    request.signal.removeEventListener("abort", abort);
  }
}
