"use client";

import Link from "next/link";
import React from "react";
import { BatchBadge } from "@/components/batch-badge";
import { batchHref, dossierHref, isFinished, missingWindowText, recordingsText, windowText } from "@/lib/batch-state";
import { isBatchList } from "@/lib/schema";

const FIRST = 5;
const MORE = 20;

function startedText(ms) {
  const day = new Date(ms);
  return Number.isNaN(day.getTime()) ? "Start time unknown" : `Started ${day.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}`;
}

function BatchRow({ batch }) {
  const started = startedText(batch.started_at_ms);
  if (!batch.readable) {
    return (
      <li tabIndex={-1}>
        <div className="batch-about">
          <h3>Batch that cannot be read</h3>
          <p>{started}. What was saved about it is damaged. Your other batches are not affected.</p>
        </div>
      </li>
    );
  }
  const team = batch.target_team_name || batch.target_team;
  return (
    <li tabIndex={-1}>
      <div className="batch-about">
        <h3>{team}</h3>
        <p>{windowText(batch.meta_window_id) || `Patch and stage: ${missingWindowText(batch.status).toLowerCase()}`}</p>
        <p>{started}</p>
      </div>
      <div className="batch-state">
        <BatchBadge status={batch.status} recordings={batch.recordings} />
        <span className="muted">{recordingsText(batch.recordings)}</span>
      </div>
      <div className="batch-links">
        <Link href={batchHref(batch.id)} className="secondary-button" aria-label={`Open batch: ${team}, ${started}`}>Open batch</Link>
        {batch.has_dossier ? <Link href={dossierHref(batch)} className="secondary-button" aria-label={`Open dossier: ${team}, ${windowText(batch.meta_window_id)}`}>Open dossier</Link> : null}
      </div>
    </li>
  );
}

export function RecentBatches() {
  const [limit, setLimit] = React.useState(FIRST);
  const [list, setList] = React.useState(null);
  const [error, setError] = React.useState("");
  const [retryKey, setRetryKey] = React.useState(0);
  const [loading, setLoading] = React.useState(true);
  const [slow, setSlow] = React.useState(false);
  const rowsRef = React.useRef(null);
  const focusRow = React.useRef(null);

  React.useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function refresh() {
      // After a failure it asks again too, so the list appears once the analyzer runs.
      let again = 5000;
      try {
        const response = await fetch(`/api/workflow/batches?limit=${limit}`, { cache: "no-store", signal: controller.signal });
        const payload = await response.json();
        if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Your batches could not be loaded.");
        if (!isBatchList(payload)) throw new Error("The analyzer sent a list of batches that this page cannot read.");
        if (controller.signal.aborted) return;
        setList(payload);
        setError("");
        again = payload.items.some((batch) => batch.readable && !isFinished(batch.status)) ? 3000 : 0;
      } catch (caught) {
        if (controller.signal.aborted) return;
        setError(caught.message);
      }
      setLoading(false);
      if (again) timer = window.setTimeout(refresh, again);
    }
    setLoading(true);
    refresh();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [limit, retryKey]);

  React.useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), 500);
    return () => window.clearTimeout(timer);
  }, []);

  // The button that asked for older batches can be gone, so the keyboard goes on at the first new one.
  React.useEffect(() => {
    if (focusRow.current === null || !list || list.items.length <= focusRow.current) return;
    rowsRef.current?.children[focusRow.current]?.focus();
    focusRow.current = null;
  }, [list]);

  function showOlder() {
    if (loading) return;
    focusRow.current = list.items.length;
    setLimit(limit + MORE);
  }

  const older = list ? list.total - list.items.length : 0;
  if (!error && !list) return slow ? <p role="status" className="muted">Loading your batches…</p> : null;
  if (!error && !list.items.length) return null;
  return (
    <section className="recent-batches" aria-labelledby="batches-heading">
      <h2 id="batches-heading">Recent batches</h2>
      {error ? (
        <div className="stack">
          <div role="alert" className="alert" data-tone="error">{error}{list ? " The list below is from before." : ""}</div>
          <div><button type="button" className="secondary-button" aria-disabled={loading} onClick={() => { if (!loading) setRetryKey((value) => value + 1); }}>{loading ? "Trying…" : "Try again"}</button></div>
        </div>
      ) : null}
      {list?.items.length ? (
        <ol className="batch-list" ref={rowsRef}>
          {list.items.map((batch) => <BatchRow key={batch.id} batch={batch} />)}
        </ol>
      ) : null}
      {older > 0 ? (
        <div className="status-line">
          <button type="button" className="secondary-button" aria-disabled={loading} onClick={showOlder}>Show older batches</button>
          <span className="muted">{list.items.length} of {list.total} shown</span>
        </div>
      ) : null}
    </section>
  );
}
