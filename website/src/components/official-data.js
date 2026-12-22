"use client";

import React from "react";

/** GRID's terms ask for this wherever its data is on screen. */
export function OfficialCredit() {
  return (
    <div className="official-credit">
      {/* eslint-disable-next-line @next/next/no-img-element -- a small local SVG needs no image service */}
      <img src="/grid-logo.svg" alt="GRID" width="57" height="36" />
      <p>Official Riot Esports Data powered by GRID. TactiCue and any product on it are not endorsed or sponsored by Riot Games or GRID.</p>
    </div>
  );
}

/** Enter the GRID key once. It goes to the local analyzer, which keeps it in this computer's private place. */
export function OfficialDataPanel() {
  const [saved, setSaved] = React.useState(null);
  const [editing, setEditing] = React.useState(false);
  const [key, setKey] = React.useState("");
  const [saving, setSaving] = React.useState(false);
  const [error, setError] = React.useState("");
  const [status, setStatus] = React.useState("");
  const inputRef = React.useRef(null);

  React.useEffect(() => {
    let cancelled = false;
    fetch("/api/workflow/official-data", { cache: "no-store" })
      .then(async (response) => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail);
        if (!cancelled) setSaved(payload.key_saved === true);
      })
      .catch(() => { if (!cancelled) setError("Unable to check whether a GRID key is saved. Start the local analyzer and reload this page."); });
    return () => { cancelled = true; };
  }, []);

  React.useEffect(() => { if (editing) inputRef.current?.focus(); }, [editing]);

  async function save(event) {
    event.preventDefault();
    if (saving) return;
    setError("");
    setStatus("");
    if (!key.trim()) {
      setError("Enter your GRID key.");
      inputRef.current?.focus();
      return;
    }
    setSaving(true);
    try {
      const response = await fetch("/api/workflow/official-data/key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "The key was not saved. Try again.");
      setKey("");
      setSaved(true);
      setEditing(false);
      setStatus("GRID accepted the key, and it is saved.");
    } catch (caught) {
      setError(caught.message);
      inputRef.current?.focus();
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel official-data" aria-labelledby="official-heading">
      <div className="panel-header"><h2 id="official-heading">Official match data</h2></div>
      <div className="panel-body stack">
        <p className="muted">With your own free GRID key, the app finds the match in a recording and compares its readings with the official record. Everything else works without one.</p>
        {saved && !editing ? (
          <div className="status-line">
            <strong>A GRID key is saved.</strong>
            <button type="button" className="secondary-button" onClick={() => { setStatus(""); setEditing(true); }}>Change key</button>
          </div>
        ) : null}
        {saved === false || editing ? (
          <form className="stack" onSubmit={save} noValidate>
            <label className="field" htmlFor="grid-key">
              <span className="field-label">GRID key</span>
              <input
                ref={inputRef}
                id="grid-key"
                type="password"
                className="input"
                value={key}
                onChange={(event) => setKey(event.target.value)}
                autoComplete="off"
                spellCheck={false}
                aria-invalid={Boolean(error)}
                aria-describedby="grid-key-help grid-key-error"
              />
            </label>
            <small id="grid-key-help" className="muted">Kept in this computer’s private key storage, not in the reports. Get one at grid.gg/riot-open-access.</small>
            <div className="status-line">
              <button type="submit" className="secondary-button" aria-disabled={saving}>{saving ? "Checking key…" : "Save key"}</button>
              {editing ? <button type="button" className="secondary-button" onClick={() => { setEditing(false); setKey(""); setError(""); }}>Cancel</button> : null}
            </div>
          </form>
        ) : null}
        <div id="grid-key-error" role={error ? "alert" : undefined} className={error ? "alert" : undefined} data-tone="error">{error}</div>
        <div role="status" className="muted">{status}</div>
        <OfficialCredit />
      </div>
    </section>
  );
}

/** Why no official match was used for a recording, and the closest ones for a person to choose from. */
export function MatchChoice({ batchId, source, onChosen }) {
  const [chosen, setChosen] = React.useState("");
  const [sending, setSending] = React.useState(false);
  const [error, setError] = React.useState("");
  const match = source.official_match;
  if (!match?.reason) return null;

  async function choose(event) {
    event.preventDefault();
    if (sending) return;
    if (!chosen) {
      setError("Choose one of the matches first.");
      return;
    }
    const [series_id, ordinal] = chosen.split("/");
    setError("");
    setSending(true);
    try {
      const response = await fetch(`/api/workflow/batches/${encodeURIComponent(batchId)}/official-match`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: source.index, series_id, ordinal: Number(ordinal) }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "The match was not saved. Try again.");
      onChosen(payload);
    } catch (caught) {
      setError(caught.message);
      setSending(false);
    }
  }

  return (
    <div className="stack">
      <p>Not compared with the official record: {match.reason.replace(/\.$/, "")}.</p>
      {match.closest.length ? (
        <form className="stack" onSubmit={choose} noValidate>
          <fieldset className="match-choice">
            <legend>Which match does this recording show?</legend>
            {match.closest.map((row) => {
              const value = `${row.series_id}/${row.ordinal}`;
              return (
                <label key={value}>
                  <input type="radio" name={`match-${source.index}`} value={value} checked={chosen === value} onChange={() => { setChosen(value); setError(""); }} />
                  <span>
                    <strong>{row.official_map}: {row.teams[0]} {row.score[0]} : {row.score[1]} {row.teams[1]}</strong>
                    <span className="muted">Map {row.ordinal}, {row.date}, {row.event}</span>
                  </span>
                </label>
              );
            })}
          </fieldset>
          {error ? <div role="alert" className="alert" data-tone="error">{error}</div> : null}
          <button type="submit" className="secondary-button" aria-disabled={sending}>{sending ? "Starting…" : "Use this match and analyze again"}</button>
          <OfficialCredit />
        </form>
      ) : null}
    </div>
  );
}
