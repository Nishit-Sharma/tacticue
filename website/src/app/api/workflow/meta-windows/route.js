import { backendUrl, forwardJson } from "../../_utils";

export async function GET() {
  try {
    return forwardJson(await fetch(backendUrl("/workflow/meta-windows"), { cache: "no-store" }));
  } catch {
    return Response.json({ detail: "Unable to load recorded Meta Windows." }, { status: 503 });
  }
}
