const LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i;

/**
 * Answer only when this computer is asked by its own name. A foreign website can point its name at this computer, and
 * its page would then count as this app's own page.
 */
export function middleware(request) {
  if (LOCAL_HOST.test(request.headers.get("host") ?? "")) return undefined;
  return Response.json({ detail: "Open TactiCue at localhost or 127.0.0.1" }, { status: 403 });
}
