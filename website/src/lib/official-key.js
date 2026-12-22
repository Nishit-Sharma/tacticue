/**
 * Save or remove the GRID key. Returns the reply and what it says. When no usable reply comes back, nobody knows whether
 * it was done, so the error is `lost`.
 */
export async function changeKey(method, body, lost) {
  try {
    const response = await fetch("/api/workflow/official-data/key", { method, headers: { "Content-Type": "application/json" }, body });
    return { ok: response.ok, payload: await response.json() };
  } catch {
    throw new Error(lost);
  }
}
