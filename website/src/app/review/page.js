"use client";

import React from "react";
import { isReviewQueue } from "@/lib/schema";

function formatTime(value) {
  if (!Number.isFinite(value)) return "Timestamp unknown";
  const seconds = Math.floor(value / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function EvidenceSource({ row, index }) {
  const href = typeof row.clip_url === "string" ? row.clip_url : typeof row.frame_url === "string" ? row.frame_url : null;
  return (
    <li>
      <strong>{row.label || `Source evidence ${index + 1}`}</strong>
      {Number.isFinite(row.timestamp_ms) ? <span className="muted"> · {formatTime(row.timestamp_ms)}</span> : null}
      {row.observation ? <div>{row.observation}</div> : null}
      {href ? <div><a href={href} target="_blank" rel="noreferrer">Open source evidence</a></div> : <div className="muted">Clip or frame unavailable</div>}
    </li>
  );
}

function ReviewItem({ item, onSaved }) {
  const [choice, setChoice] = React.useState("");
  const [reason, setReason] = React.useState("");
  const [author, setAuthor] = React.useState("");
  const [saving, setSaving] = React.useState(false);
  const [message, setMessage] = React.useState("");
  const statusRef = React.useRef(null);
  const choices = Array.isArray(item.competing_facts) ? item.competing_facts : [];
  const selected = choices[Number(choice)];
  const correctionKind = selected?.correction_kind || item.correction_kind;
  const targetId = selected?.target_id || item.target_id;
  const canCorrect = selected?.replacement && correctionKind && Number.isInteger(targetId);

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (!canCorrect || !reason.trim() || !author.trim()) {
      setMessage("Select a supported fact, enter a correction reason, and identify the analyst.");
      window.requestAnimationFrame(() => statusRef.current?.focus());
      return;
    }
    setSaving(true);
    try {
      const response = await fetch("/api/workflow/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          correction_kind: correctionKind,
          map_game_id: item.map_game_id,
          target_id: targetId,
          replacement: selected.replacement,
          reason,
          author,
          review_item_key: item.key,
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Unable to save the correction");
      setMessage("Correction saved. Affected analysis stages are now marked for recomputation.");
      await onSaved(item.key);
    } catch (caught) {
      setMessage(caught.message);
    } finally {
      setSaving(false);
      window.requestAnimationFrame(() => statusRef.current?.focus());
    }
  }

  return (
    <details className="review-item" open={item.critical}>
      <summary>
        <span className="status-line">
          <span className="status-badge" data-status={item.critical ? "critical" : "unknown"}>{item.critical ? "Critical" : "Review"}</span>
          <strong>{item.message}</strong>
          <span className="muted mono">Map Game {item.map_game_id}{item.round_id ? ` · Round ${item.round_id}` : ""}</span>
        </span>
      </summary>
      <div className="detail-body stack">
        <div className="metric-grid">
          <div className="metric"><span className="section-label">Start</span><strong>{formatTime(item.start_ms)}</strong></div>
          <div className="metric"><span className="section-label">End</span><strong>{formatTime(item.end_ms)}</strong></div>
          <div className="metric"><span className="section-label">Code</span><strong>{item.code}</strong></div>
          <div className="metric"><span className="section-label">Effect</span><strong>{item.effect || "Downstream effect unknown"}</strong></div>
        </div>

        <section aria-labelledby={`evidence-${item.key}`}>
          <h3 id={`evidence-${item.key}`}>Source evidence</h3>
          {item.source_evidence?.length ? (
            <ul className="evidence-list">{item.source_evidence.map((row, index) => <EvidenceSource key={row.id || index} row={row} index={index} />)}</ul>
          ) : (
            <div className="empty-state">No source frame or clip was attached. Treat this boundary as unknown until it is reviewed in the VOD.</div>
          )}
        </section>

        {choices.length ? (
          <form className="stack" onSubmit={submit} noValidate>
            <fieldset className="stack">
              <legend className="field-label">Choose the observed fact</legend>
              {choices.map((fact, index) => (
                <label key={fact.id || index} className="source-row panel-body">
                  <input type="radio" name={`fact-${item.key}`} value={index} checked={choice === String(index)} onChange={(event) => setChoice(event.target.value)} />{" "}
                  <strong>{fact.label || `Candidate ${index + 1}`}</strong>
                  {fact.evidence ? <div className="muted">{fact.evidence}</div> : null}
                </label>
              ))}
            </fieldset>
            <label className="field" htmlFor={`reason-${item.key}`}>
              <span className="field-label">Correction reason</span>
              <textarea id={`reason-${item.key}`} className="input" value={reason} onChange={(event) => setReason(event.target.value)} placeholder="State what you verified in the source footage" />
            </label>
            <label className="field" htmlFor={`author-${item.key}`}>
              <span className="field-label">Analyst</span>
              <input id={`author-${item.key}`} className="input" value={author} onChange={(event) => setAuthor(event.target.value)} placeholder="Name or team email" autoComplete="name" />
            </label>
            <div className="form-actions">
              <button type="submit" className="primary-button" disabled={saving}>{saving ? "Saving correction…" : "Save correction"}</button>
              <span className="muted">The original detector output remains in the audit trail.</span>
            </div>
          </form>
        ) : (
          <div className="alert" data-tone="warning">Competing facts or a correction target are unavailable. Inspect the source footage before resolving this item.</div>
        )}
        <div ref={statusRef} role="status" tabIndex={-1}>{message}</div>
      </div>
    </details>
  );
}

export default function ReviewPage() {
  const [payload, setPayload] = React.useState(null);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState("");

  const load = React.useCallback(async () => {
    setError("");
    try {
      const response = await fetch("/api/workflow/review", { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Unable to load the review queue");
      if (!isReviewQueue(data)) throw new Error("The local analyzer returned an invalid review queue");
      setPayload(data);
    } catch (caught) {
      setError(caught.message);
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => { load(); }, [load]);

  async function onSaved(key) {
    setPayload((current) => ({ ...current, items: current.items.filter((item) => item.key !== key), critical_count: Math.max(0, current.critical_count - 1) }));
  }

  const items = Array.isArray(payload?.items) ? payload.items : [];
  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Review</div>
          <h1>Resolve critical ambiguities</h1>
          <p>Compare detector facts against source evidence. Corrections are append-only and invalidate only the affected downstream stages.</p>
        </div>
        {payload ? <span className="status-badge" data-status={payload.critical_count ? "critical" : "ready"}>{payload.critical_count} critical</span> : null}
      </header>

      {loading ? <div role="status" className="panel panel-body">Loading the review queue…</div> : null}
      {error ? (
        <div role="alert" className="panel panel-body stack">
          <div className="alert" data-tone="error">{error}</div>
          <button type="button" className="secondary-button" onClick={load}>Retry review queue</button>
        </div>
      ) : null}
      {!loading && !error && !items.length ? (
        <div className="panel panel-body empty-state">
          <h2>No ambiguities need review</h2>
          <p>Completed Map Games can proceed to the dossier. New critical detector conflicts will appear here.</p>
        </div>
      ) : null}
      {items.length ? <section className="stack" aria-label="Ambiguities">{items.map((item) => <ReviewItem key={item.key} item={item} onSaved={onSaved} />)}</section> : null}
    </main>
  );
}
