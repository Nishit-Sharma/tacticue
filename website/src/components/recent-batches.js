"use client";

import Link from "next/link";
import React from "react";
import { BatchBadge } from "@/components/batch-badge";
import { askAgainIn, batchHref, finishedText, focusAfterList, listedDossierHref, missingWindowText, recordingsText, windowText } from "@/lib/batch-state";
import { isBatchList } from "@/lib/schema";

const FIRST = 5;
const MORE = 20;

function startedText(ms) {
  const day = new Date(ms);
  return ms === null || Number.isNaN(day.getTime()) ? "Start time unknown" : `Started ${day.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}`;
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
  const dossier = listedDossierHref(batch);
  return (
    <li tabIndex={-1}>
      <div className="batch-about">
        <h3>{team}</h3>
        <p>{windowText(batch) || `Patch and stage: ${missingWindowText(batch.status).toLowerCase()}`}</p>
        <p>{started}</p>
      </div>
      <div className="batch-state">
        <BatchBadge status={batch.status} recordings={batch.recordings} />
        <span className="muted">{recordingsText(batch.recordings)}</span>
        {(batch.notes || []).map((note) => <span key={note} className="muted">{note}</span>)}
      </div>
      <div className="batch-links">
        <Link href={batchHref(batch.id)} className="secondary-button" aria-label={`Open batch: ${team}, ${started}`}>Open batch</Link>
        {dossier ? <Link href={dossier} className="secondary-button" aria-label={`Open dossier: ${team}, ${windowText(batch)}`}>Open dossier</Link> : null}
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
  const [finished, setFinished] = React.useState("");
  const headingRef = React.useRef(null);
  const rowsRef = React.useRef(null);
  const olderRef = React.useRef(null);
  const retryRef = React.useRef(null);
  const shown = React.useRef([]);
  // Where the keyboard goes after an answer that takes away the button it is on: a row's number, or "heading".
  const nextFocus = React.useRef(null);

  React.useEffect(() => {
    const controller = new AbortController();
    let timer;
    let asking = false;
    async function refresh() {
      window.clearTimeout(timer);
      if (asking) return;
      asking = true;
      let failed = false;
      try {
        const response = await fetch(`/api/workflow/batches?limit=${limit}`, { cache: "no-store", signal: controller.signal });
        const payload = await response.json();
        if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Your batches could not be loaded.");
        if (!isBatchList(payload)) throw new Error("The analyzer sent a list of batches that this page cannot read.");
        if (controller.signal.aborted) return;
        const news = finishedText(shown.current, payload.items);
        if (news) setFinished(news);
        if (document.activeElement && document.activeElement === retryRef.current) nextFocus.current = "heading";
        shown.current = payload.items;
        setList(payload);
        setError("");
      } catch (caught) {
        if (controller.signal.aborted) return;
        failed = true;
        setError(caught.message);
      }
      asking = false;
      setLoading(false);
      const wait = askAgainIn({ items: shown.current, failed, hidden: document.hidden });
      if (wait !== null) timer = window.setTimeout(refresh, wait);
    }
    function onVisibility() {
      if (document.hidden) window.clearTimeout(timer);
      else refresh();
    }
    setLoading(true);
    refresh();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [limit, retryKey]);

  React.useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), 500);
    return () => window.clearTimeout(timer);
  }, []);

  React.useEffect(() => {
    const wanted = nextFocus.current;
    if (wanted === null || !list) return;
    nextFocus.current = null;
    const next = focusAfterList({
      wanted, rows: list.items.length, movedOn: ![document.body, olderRef.current].includes(document.activeElement),
    });
    if (next !== null) (next === "heading" ? headingRef.current : rowsRef.current?.children[next])?.focus();
  }, [list]);

  function showOlder() {
    if (loading) return;
    nextFocus.current = list.items.length;
    setLimit(limit + MORE);
  }

  const older = list ? list.total - list.items.length : 0;
  const status = <p role="status" className="sr-only">{finished}</p>;
  if (!error && !list) return <>{status}{slow ? <p role="status" className="muted">Loading your batches…</p> : null}</>;
  if (!error && !list.items.length) return status;
  return (<>
    {status}
    <section className="recent-batches" aria-labelledby="batches-heading">
      <h2 id="batches-heading" ref={headingRef} tabIndex={-1}>Recent batches</h2>
      {error ? (
        <div className="stack">
          <div role="alert" className="alert" data-tone="error">{error}{list ? " The list below is from before." : ""}</div>
          <div><button ref={retryRef} type="button" className="secondary-button" aria-disabled={loading} onClick={() => { if (!loading) setRetryKey((value) => value + 1); }}>{loading ? "Trying…" : "Try again"}</button></div>
        </div>
      ) : null}
      {list?.items.length ? (
        <ol className="batch-list" ref={rowsRef}>
          {list.items.map((batch) => <BatchRow key={batch.id} batch={batch} />)}
        </ol>
      ) : null}
      {older > 0 ? (
        <div className="status-line">
          <button ref={olderRef} type="button" className="secondary-button" aria-disabled={loading} onClick={showOlder}>Show older batches</button>
          <span className="muted">{list.items.length} of {list.total} shown</span>
        </div>
      ) : null}
    </section>
  </>);
}
