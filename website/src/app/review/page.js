"use client";
/* eslint-disable @next/next/no-img-element */

import React from "react";
import { isReviewQueue, safeEvidenceHref } from "@/lib/schema";
import { formatTime, itemForHash, noEvidenceText, placeText } from "./page-state";

function EvidenceSource({ row, index, opened }) {
  const href = safeEvidenceHref(row.clip_url) || safeEvidenceHref(row.frame_url);
  return (
    <li className="evidence-source">
      <div><strong>{row.label || `Source evidence ${index + 1}`}</strong>{Number.isFinite(row.timestamp_ms) ? <span className="muted"> · {formatTime(row.timestamp_ms)}</span> : null}</div>
      {href && row.role === "clip" && opened ? <video src={href} controls muted playsInline preload="metadata" aria-label={row.label || `Evidence clip ${index + 1}`} /> : null}
      {href && row.role !== "clip" ? <img src={href} loading="lazy" alt={row.label || `Evidence crop ${index + 1}`} /> : null}
      {row.observation ? <div>{row.observation}</div> : null}
      {href ? <a href={href} target="_blank" rel="noreferrer">Open source evidence</a> : <div className="muted">Clip or frame unavailable</div>}
    </li>
  );
}

function ReviewItem({ item, onSaved }) {
  const [choice, setChoice] = React.useState("");
  const [decision, setDecision] = React.useState("");
  const [editedFact, setEditedFact] = React.useState("");
  const [reason, setReason] = React.useState("");
  const [author, setAuthor] = React.useState("");
  const [saving, setSaving] = React.useState(false);
  const [message, setMessage] = React.useState("");
  // A closed item still loads its clip, and a map has hundreds of them.
  const [opened, setOpened] = React.useState(item.critical);
  const statusRef = React.useRef(null);
  const choiceRef = React.useRef(null);
  const reasonRef = React.useRef(null);
  const authorRef = React.useRef(null);
  const choices = Array.isArray(item.competing_facts) ? item.competing_facts : [];
  const visionReview = item.kind === "vision_detection" || item.kind === "vision_observation";
  const selected = visionReview ? choices[0] : choice === "" ? undefined : choices[Number(choice)];
  const correctionKind = selected?.correction_kind || item.correction_kind;
  const targetId = selected?.target_id || item.target_id;
  const canCorrect = correctionKind && Number.isInteger(targetId) && (visionReview ? Boolean(decision) : selected?.replacement);

  // A kill also shows the killfeed row it was read from. A decision is about the kill.
  const detectorFacts = visionReview ? choices.map((fact, index) => (
    <section key={fact.id || index} className="fact-evidence" aria-labelledby={`fact-${index}-${item.key}`}>
      <div className="fact-meta">
        <h3 id={`fact-${index}-${item.key}`}>{choices.length > 1 ? fact.label : "Detector fact"}</h3>
        <span>{Number.isFinite(fact.confidence) ? `${Math.round(fact.confidence * 100)}% confidence` : "Confidence unavailable"}</span>
        <span>Coverage: {fact.coverage || "unknown"}</span>
      </div>
      <pre>{JSON.stringify(fact.original || {}, null, 2)}</pre>
    </section>
  )) : null;
  const missingEvidence = noEvidenceText(item);

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (!canCorrect) {
      setMessage("Select a supported fact.");
      window.requestAnimationFrame(() => choiceRef.current?.focus());
      return;
    }
    if (!reason.trim()) {
      setMessage("Enter what you verified in the source footage.");
      window.requestAnimationFrame(() => reasonRef.current?.focus());
      return;
    }
    if (!author.trim()) {
      setMessage("Enter the analyst name or team email.");
      window.requestAnimationFrame(() => authorRef.current?.focus());
      return;
    }
    let replacement = selected?.replacement;
    if (visionReview) {
      replacement = { decision };
      if (decision === "edit") {
        try {
          const parsed = JSON.parse(editedFact);
          if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
          replacement = { decision, ...parsed };
        } catch {
          setMessage("Enter the edited fact as a valid JSON object.");
          return;
        }
      }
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
          replacement,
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
      window.requestAnimationFrame(() => statusRef.current?.focus());
    } finally {
      setSaving(false);
    }
  }

  return (
    <details id={item.key} className="review-item" open={item.critical} onToggle={(event) => { if (event.currentTarget.open) setOpened(true); }}>
      <summary>
        <span className="status-line">
          <span className="status-badge" data-status={item.critical ? "critical" : "unknown"}>{item.critical ? "Critical" : item.not_correctable ? "View only" : "Review"}</span>
          <strong>{item.message}</strong>
          <span className="muted mono">{placeText(item)}</span>
        </span>
      </summary>
      <div className="detail-body stack">
        {item.not_correctable ? <p className="alert" data-tone="warning">{item.not_correctable}</p> : null}
        <div className="metric-grid">
          <div className="metric"><span className="section-label">Start</span><strong>{formatTime(item.start_ms)}</strong></div>
          <div className="metric"><span className="section-label">End</span><strong>{formatTime(item.end_ms)}</strong></div>
          <div className="metric"><span className="section-label">Code</span><strong>{item.code}</strong></div>
          <div className="metric"><span className="section-label">Effect</span><strong>{item.effect || "Downstream effect unknown"}</strong></div>
        </div>

        {item.source_evidence?.length || missingEvidence ? <section aria-labelledby={`evidence-${item.key}`}>
          <h3 id={`evidence-${item.key}`}>Source evidence</h3>
          {item.source_evidence?.length ? (
            <ul className="evidence-list evidence-grid">{item.source_evidence.map((row, index) => <EvidenceSource key={row.id || index} row={row} index={index} opened={opened} />)}</ul>
          ) : (
            <div className="empty-state">{missingEvidence}</div>
          )}
        </section> : null}

        {item.not_correctable ? detectorFacts : choices.length ? (
          <form className="stack" onSubmit={submit} noValidate>
            {visionReview ? (
              <>
                {detectorFacts}
                <fieldset className="decision-grid" aria-describedby={`status-${item.key}`}>
                  <legend className="field-label">Review decision</legend>
                  {["accept", "edit", "reject"].map((value, index) => (
                    <label key={value} className="source-row panel-body">
                      <input ref={index === 0 ? choiceRef : undefined} type="radio" name={`decision-${item.key}`} value={value} checked={decision === value} onChange={(event) => {
                        setDecision(event.target.value);
                        if (event.target.value === "edit" && !editedFact) setEditedFact(JSON.stringify(selected?.original || {}, null, 2));
                      }} />{" "}
                      <strong>{value[0].toUpperCase() + value.slice(1)}</strong>
                    </label>
                  ))}
                </fieldset>
                {decision === "edit" ? (
                  <label className="field" htmlFor={`edited-${item.key}`}>
                    <span className="field-label">Edited fact JSON</span>
                    <textarea id={`edited-${item.key}`} className="input mono" value={editedFact} onChange={(event) => setEditedFact(event.target.value)} aria-describedby={`status-${item.key}`} />
                  </label>
                ) : null}
              </>
            ) : (
              <fieldset className="stack" aria-describedby={`status-${item.key}`}>
                <legend className="field-label">Choose the observed fact</legend>
                {choices.map((fact, index) => (
                  <label key={fact.id || index} className="source-row panel-body">
                    <input ref={index === 0 ? choiceRef : undefined} type="radio" name={`fact-${item.key}`} value={index} checked={choice === String(index)} onChange={(event) => setChoice(event.target.value)} />{" "}
                    <strong>{fact.label || `Candidate ${index + 1}`}</strong>
                    {fact.evidence ? <div className="muted">{fact.evidence}</div> : null}
                  </label>
                ))}
              </fieldset>
            )}
            <label className="field" htmlFor={`reason-${item.key}`}>
              <span className="field-label">Correction reason</span>
              <textarea ref={reasonRef} id={`reason-${item.key}`} className="input" value={reason} onChange={(event) => setReason(event.target.value)} placeholder="State what you verified in the source footage" aria-invalid={Boolean(message) && !reason.trim()} aria-describedby={`status-${item.key}`} />
            </label>
            <label className="field" htmlFor={`author-${item.key}`}>
              <span className="field-label">Analyst</span>
              <input ref={authorRef} id={`author-${item.key}`} name="analyst" className="input" value={author} onChange={(event) => setAuthor(event.target.value)} placeholder="Name or team email" autoComplete="name" aria-invalid={Boolean(message) && !author.trim()} aria-describedby={`status-${item.key}`} />
            </label>
            <div className="form-actions">
              <button type="submit" className="primary-button" disabled={saving}>{saving ? "Saving correction…" : "Save correction"}</button>
              <span className="muted">The original detector output remains in the audit trail.</span>
            </div>
          </form>
        ) : (
          <div className="alert" data-tone="warning">Competing facts or a correction target are unavailable. Inspect the source footage before resolving this item.</div>
        )}
        <div id={`status-${item.key}`} ref={statusRef} role="status" tabIndex={-1}>{message}</div>
      </div>
    </details>
  );
}

export default function ReviewPage() {
  const [payload, setPayload] = React.useState(null);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState("");
  const [notice, setNotice] = React.useState("");
  const headingRef = React.useRef(null);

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

  const items = Array.isArray(payload?.items) ? payload.items : [];
  const loaded = Boolean(payload);
  const itemsRef = React.useRef(items);
  itemsRef.current = items;
  React.useEffect(() => {
    function openLinked() {
      const card = document.getElementById(itemForHash(itemsRef.current, window.location.hash)?.key);
      if (!card) return;
      card.open = true;
      card.scrollIntoView();
      card.querySelector("summary").focus({ preventScroll: true });
    }
    openLinked();
    window.addEventListener("hashchange", openLinked);
    return () => window.removeEventListener("hashchange", openLinked);
  }, [loaded]);

  async function onSaved(key) {
    setPayload((current) => {
      const removed = current.items.find((item) => item.key === key);
      return {
        ...current,
        items: current.items.filter((item) => item.key !== key),
        critical_count: Math.max(0, current.critical_count - Number(Boolean(removed?.critical))),
      };
    });
    setNotice("Correction saved. Affected analysis stages are marked for recomputation.");
    window.requestAnimationFrame(() => headingRef.current?.focus());
  }

  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Review</div>
          <h1 ref={headingRef} tabIndex={-1}>Resolve critical ambiguities</h1>
          <p>Compare detector facts against source evidence. Corrections are append-only and invalidate only the affected downstream stages.</p>
        </div>
        {payload ? <span className="status-badge" data-status={payload.critical_count ? "critical" : "ready"}>{payload.critical_count} critical</span> : null}
      </header>

      {loading ? <div role="status" className="panel panel-body">Loading the review queue…</div> : null}
      <div role="status" className="muted">{notice}</div>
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
