"use client";
/* eslint-disable @next/next/no-img-element */

import React from "react";
import { isReviewQueue, safeEvidenceHref } from "@/lib/schema";
import { confidenceText, coverageText, decisionText, formatTime, itemForHash, noEvidenceText, placeText } from "./page-state";

const SAVED = "Correction saved. Everything that depends on it will be worked out again.";

function EvidenceSource({ row, index, opened }) {
  const href = safeEvidenceHref(row.clip_url) || safeEvidenceHref(row.frame_url);
  return (
    <li className="evidence-source">
      <div><strong>{row.label || `Picture or clip ${index + 1}`}</strong>{Number.isFinite(row.timestamp_ms) ? <span className="muted"> · {formatTime(row.timestamp_ms)}</span> : null}</div>
      {href && row.role === "clip" && opened ? <video src={href} controls muted playsInline preload="metadata" aria-label={row.label || `Clip ${index + 1}`} /> : null}
      {href && row.role !== "clip" ? <img src={href} loading="lazy" alt={row.label || `Picture ${index + 1}`} /> : null}
      {row.observation ? <div>{row.observation}</div> : null}
      {href ? <a href={href} target="_blank" rel="noreferrer">Open in a new tab</a> : <div className="muted">No clip or picture was saved</div>}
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
        <h3 id={`fact-${index}-${item.key}`}>{choices.length > 1 ? fact.label : "What the app read"}</h3>
        <span>{confidenceText(fact.confidence)}</span>
        <span>{coverageText(fact.coverage)}</span>
        {fact.decision ? <strong>{decisionText(fact.decision)}</strong> : null}
      </div>
      <pre>{JSON.stringify(fact.current || fact.original || {}, null, 2)}</pre>
    </section>
  )) : null;
  const missingEvidence = noEvidenceText(item);

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (!canCorrect) {
      setMessage("Choose one of the options first.");
      window.requestAnimationFrame(() => choiceRef.current?.focus());
      return;
    }
    if (!reason.trim()) {
      setMessage("Write down what you saw in the recording.");
      window.requestAnimationFrame(() => reasonRef.current?.focus());
      return;
    }
    if (!author.trim()) {
      setMessage("Enter your name or team email.");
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
          setMessage("The corrected values are not valid JSON. Check the brackets and quotes.");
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
          shown_result: item.shown_result,
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "The correction could not be saved");
      setMessage(SAVED);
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
          <span className="status-badge" data-status={item.critical ? "critical" : "unknown"}>{item.critical ? "Undecided" : item.not_correctable ? "View only" : "Optional"}</span>
          <strong>{item.message}</strong>
          <span className="muted mono">{placeText(item)}</span>
        </span>
      </summary>
      <div className="detail-body stack">
        {item.not_correctable ? <p className="alert" data-tone="warning">{item.not_correctable}</p> : null}
        {item.note ? <p className="alert" data-tone="warning">{item.note}</p> : null}
        <div className="metric-grid">
          <div className="metric"><span className="section-label">Start</span><strong>{formatTime(item.start_ms)}</strong></div>
          <div className="metric"><span className="section-label">End</span><strong>{formatTime(item.end_ms)}</strong></div>
          <div className="metric"><span className="section-label">Effect</span><strong>{item.effect || "Not known"}</strong></div>
        </div>

        {item.source_evidence?.length || missingEvidence ? <section aria-labelledby={`evidence-${item.key}`}>
          <h3 id={`evidence-${item.key}`}>From the recording</h3>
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
                  <legend className="field-label">Your decision</legend>
                  {["accept", "edit", "reject"].map((value, index) => (
                    <label key={value} className="source-row panel-body">
                      <input ref={index === 0 ? choiceRef : undefined} type="radio" name={`decision-${item.key}`} value={value} checked={decision === value} onChange={(event) => {
                        setDecision(event.target.value);
                        if (event.target.value === "edit" && !editedFact) setEditedFact(JSON.stringify(selected?.current || selected?.original || {}, null, 2));
                      }} />{" "}
                      <strong>{value[0].toUpperCase() + value.slice(1)}</strong>
                    </label>
                  ))}
                </fieldset>
                {decision === "edit" ? (
                  <label className="field" htmlFor={`edited-${item.key}`}>
                    <span className="field-label">Corrected values (JSON)</span>
                    <textarea id={`edited-${item.key}`} className="input mono" value={editedFact} onChange={(event) => setEditedFact(event.target.value)} aria-describedby={`status-${item.key}`} />
                  </label>
                ) : null}
              </>
            ) : (
              <fieldset className="stack" aria-describedby={`status-${item.key}`}>
                <legend className="field-label">What did you see?</legend>
                {choices.map((fact, index) => (
                  <label key={fact.id || index} className="source-row panel-body">
                    <input ref={index === 0 ? choiceRef : undefined} type="radio" name={`fact-${item.key}`} value={index} checked={choice === String(index)} onChange={(event) => setChoice(event.target.value)} />{" "}
                    <strong>{fact.label || `Option ${index + 1}`}</strong>
                    {fact.evidence ? <div className="muted">{fact.evidence}</div> : null}
                  </label>
                ))}
              </fieldset>
            )}
            <label className="field" htmlFor={`reason-${item.key}`}>
              <span className="field-label">Reason</span>
              <textarea ref={reasonRef} id={`reason-${item.key}`} className="input" value={reason} onChange={(event) => setReason(event.target.value)} placeholder="What did you see in the recording?" aria-invalid={Boolean(message) && !reason.trim()} aria-describedby={`status-${item.key}`} />
            </label>
            <label className="field" htmlFor={`author-${item.key}`}>
              <span className="field-label">Analyst</span>
              <input ref={authorRef} id={`author-${item.key}`} name="analyst" className="input" value={author} onChange={(event) => setAuthor(event.target.value)} placeholder="Name or team email" autoComplete="name" aria-invalid={Boolean(message) && !author.trim()} aria-describedby={`status-${item.key}`} />
            </label>
            <div className="form-actions">
              <button type="submit" className="primary-button" disabled={saving}>{saving ? "Saving correction…" : "Save correction"}</button>
              <span className="muted">What the app first read is kept.</span>
            </div>
          </form>
        ) : (
          <div className="alert" data-tone="warning">This can’t be settled on this page. Check the recording at this time.</div>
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
      if (!response.ok) throw new Error(data.detail || "The list could not be loaded");
      if (!isReviewQueue(data)) throw new Error("The app sent a list this page can’t read");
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
    setNotice(SAVED);
    window.requestAnimationFrame(() => headingRef.current?.focus());
  }

  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Review</div>
          <h1 ref={headingRef} tabIndex={-1}>Check what the app read</h1>
          <p>Compare what the app read with the recording. A correction never overwrites what the app first read.</p>
        </div>
        {payload ? <span className="status-badge" data-status={payload.critical_count ? "critical" : "ready"}>{payload.critical_count} undecided</span> : null}
      </header>

      {loading ? <div role="status" className="panel panel-body">Loading the list…</div> : null}
      <div role="status" className="muted">{notice}</div>
      {error ? (
        <div role="alert" className="panel panel-body stack">
          <div className="alert" data-tone="error">{error}</div>
          <button type="button" className="secondary-button" onClick={load}>Try again</button>
        </div>
      ) : null}
      {!loading && !error && !items.length ? (
        <div className="panel panel-body empty-state">
          <h2>Nothing to check</h2>
          <p>Finished maps can go into a report. Anything the app is unsure about will appear here.</p>
        </div>
      ) : null}
      {items.length ? <section className="stack" aria-label="Things to check">{items.map((item) => <ReviewItem key={item.key} item={item} onSaved={onSaved} />)}</section> : null}
    </main>
  );
}
