"use client";

import Link from "next/link";
import React from "react";
import { batchHref } from "@/lib/batch-state";

const sentence = (text) => (text ? ` ${text.replace(/\.$/, "")}.` : "");

/**
 * The recordings of a report whose match is not known yet. Opening the page lets the app look again when it has not done so
 * for an hour, and while it looks the page asks how far it is. onFound loads the page's own content again, because the
 * rounds have left it.
 */
export function MatchSearch({ team, window: metaWindow, onFound }) {
  const [items, setItems] = React.useState([]);
  const [error, setError] = React.useState("");
  const ask = React.useCallback(async (again) => {
    const response = await fetch("/api/workflow/match-search", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target_team: team, meta_window_id: metaWindow, again }),
    });
    const payload = await response.json();
    if (!response.ok || !Array.isArray(payload.items)) throw new Error(typeof payload.detail === "string" ? payload.detail : "The app did not answer. Try again.");
    return payload.items;
  }, [team, metaWindow]);
  const looking = items.some((row) => row.looking);
  const waited = React.useRef(false);
  React.useEffect(() => {
    if (waited.current && !looking && items.some((row) => row.batch_id)) onFound();
    waited.current = looking;
  }, [items, looking, onFound]);
  // Without an official match there is nothing to say about most reports, so an answer that does not come is not an error.
  React.useEffect(() => {
    let cancelled = false;
    const refresh = () => ask(false).then((rows) => { if (!cancelled) setItems(rows); }, () => {});
    refresh();
    const timer = looking ? window.setInterval(refresh, 3000) : null;
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [ask, looking]);

  if (!items.length) return null;
  const waiting = items.filter((row) => !row.batch_id);
  return (
    <div className="alert stack match-search" data-tone="warning">
      <div role="status">
        {items.filter((row) => row.batch_id).map((row) => (
          <p key={row.id}>The match of {row.recording} was found, and its rounds are in the report of that match. <Link href={batchHref(row.batch_id)}>Open its batch</Link></p>
        ))}
        {waiting.map((row) => <p key={row.id}><strong>Match not known yet: {row.recording}.</strong>{row.looking ? " The app is looking for it now." : sentence(row.reason)}</p>)}
      </div>
      {waiting.length ? (
        <div className="status-line">
          <button type="button" className="secondary-button" aria-disabled={looking} onClick={() => { if (!looking) { setError(""); ask(true).then(setItems, (caught) => setError(caught.message)); } }}>Look for the match again</button>
          <span className="muted">The app also looks by itself when you open this page, at most once an hour.</span>
        </div>
      ) : null}
      {error ? <div role="alert">{error}</div> : null}
    </div>
  );
}
