"use client";

import { usePathname } from "next/navigation";
import React from "react";

const CHECK_AGAIN_MS = 2000;

/** GRID's terms ask for this wherever its data is on screen. The analyzer decides that, in one place for every page. */
export function OfficialCredit() {
  const pathname = usePathname();
  const [needed, setNeeded] = React.useState(false);

  React.useEffect(() => {
    if (needed) return undefined;
    let cancelled = false;
    let timer;
    async function check() {
      try {
        const response = await fetch("/api/workflow/official-data/credit", { cache: "no-store" });
        const payload = await response.json();
        if (!cancelled && payload.needed === true) setNeeded(true);
      } catch {
        // The analyzer is not running, so no page has anything of GRID's to show yet.
      }
      // A batch can find its match while the page is open.
      if (!cancelled) timer = window.setTimeout(check, CHECK_AGAIN_MS);
    }
    check();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [needed, pathname]);

  if (!needed) return null;
  return (
    <footer className="official-credit">
      {/* eslint-disable-next-line @next/next/no-img-element -- a small local SVG needs no image service */}
      <img src="/grid-logo.svg" alt="GRID" width="57" height="36" />
      <p>Official Riot Esports Data powered by GRID. TactiCue and any product on it are not endorsed or sponsored by Riot Games or GRID.</p>
    </footer>
  );
}
