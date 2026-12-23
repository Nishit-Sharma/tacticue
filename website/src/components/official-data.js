"use client";

import React from "react";
import { formatTime } from "@/app/review/page-state";
import { changeKey } from "@/lib/official-key";
import { matchParts } from "@/lib/official-search";

/** Enter the GRID key once, or remove it. The local analyzer keeps it in this computer's private place. */
export function OfficialDataPanel() {
  const [saved, setSaved] = React.useState(null);
  const [fromFile, setFromFile] = React.useState(false);
  const [editing, setEditing] = React.useState(false);
  const [removal, setRemoval] = React.useState("");
  const [key, setKey] = React.useState("");
  const [saving, setSaving] = React.useState(false);
  const [error, setError] = React.useState("");
  const [status, setStatus] = React.useState("");
  const inputRef = React.useRef(null);
  const changeRef = React.useRef(null);
  const focusChange = React.useRef(false);
  const removeRef = React.useRef(null);
  const keepRef = React.useRef(null);
  const statusRef = React.useRef(null);

  React.useEffect(() => {
    let cancelled = false;
    fetch("/api/workflow/official-data", { cache: "no-store" })
      .then(async (response) => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail);
        if (cancelled) return;
        setFromFile(payload.key_file === true);
        setSaved(payload.key_saved === true);
      })
      .catch(() => { if (!cancelled) setError("Unable to check whether a GRID key is saved. Start the local analyzer and reload this page."); });
    return () => { cancelled = true; };
  }, []);

  React.useEffect(() => { if (editing) inputRef.current?.focus(); }, [editing]);

  // The form is gone after saving or cancelling, so the keyboard goes on at the button that opens it again.
  React.useEffect(() => {
    if (!focusChange.current || !saved || editing) return;
    focusChange.current = false;
    changeRef.current?.focus();
  }, [saved, editing]);

  React.useEffect(() => { if (removal === "asking") keepRef.current?.focus(); }, [removal]);

  function keep() {
    setRemoval("");
    setError("");
    removeRef.current?.focus();
  }

  async function remove() {
    if (removal === "removing") return;
    setError("");
    setRemoval("removing");
    try {
      const { ok, payload } = await changeKey("DELETE", undefined,
        "TactiCue did not answer, so the key may still be saved. Start TactiCue again and reload this page.");
      if (!ok || payload.key_saved !== false) throw new Error(payload.detail || "The key may still be saved. Try again.");
      setSaved(false);
      setRemoval("");
      setStatus(`${payload.removed ? "The GRID key was removed." : "There was no saved GRID key to remove."} No key is saved now. Matches found earlier stay in your reports, and you can still analyze a recording when you choose its event yourself.`);
      statusRef.current?.focus();
    } catch (caught) {
      setError(caught.message);
      setRemoval("asking");
    }
  }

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
      const { ok, payload } = await changeKey("POST", JSON.stringify({ key }),
        "TactiCue did not answer, so the app may not have saved the key. Start TactiCue again and reload this page.");
      if (!ok) throw new Error(payload.detail || "The key was not saved. Try again.");
      setKey("");
      focusChange.current = true;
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
        <p className="muted">With your own free GRID key, the app finds the match in a recording and compares its readings with the official record. Without a key, the app still reads the scoreboard, but it cannot save rounds or kills for a match it does not know.</p>
        {saved !== null && fromFile ? (
          <p><strong>{saved ? "The GRID key comes from a file." : "No GRID key could be read from its file."}</strong> The setting GRID_KEY_FILE names that file. The app only reads it, so change or remove the key there.</p>
        ) : null}
        {saved && !fromFile && !editing ? (
          <div className="status-line">
            <strong>A GRID key is saved.</strong>
            <button ref={changeRef} type="button" className="secondary-button" aria-disabled={removal === "removing"} onClick={() => { if (removal === "removing") return; setStatus(""); setRemoval(""); setError(""); setEditing(true); }}>Change key</button>
            <button ref={removeRef} type="button" className="secondary-button" aria-expanded={Boolean(removal)} aria-controls="grid-key-removal" aria-disabled={removal === "removing"} onClick={() => { if (removal === "removing") return; if (removal) { keep(); return; } setStatus(""); setRemoval("asking"); }}>Remove key</button>
          </div>
        ) : null}
        <div id="grid-key-removal" hidden={!removal}>
          {removal ? (
            <div className="stack" role="group" aria-labelledby="grid-key-question" aria-describedby="grid-key-effect" onKeyDown={(event) => { if (event.key === "Escape" && removal === "asking") keep(); }}>
              <strong id="grid-key-question">Remove the GRID key from this computer?</strong>
              <p id="grid-key-effect" className="muted">The app can then no longer look for new matches. Matches it has found stay in your reports.</p>
              <div className="status-line">
                <button ref={keepRef} type="button" className="secondary-button" aria-disabled={removal === "removing"} onClick={() => { if (removal === "asking") keep(); }}>Keep the key</button>
                <button type="button" className="secondary-button" data-tone="danger" aria-disabled={removal === "removing"} onClick={remove}>{removal === "removing" ? "Removing key…" : "Yes, remove the key"}</button>
              </div>
            </div>
          ) : null}
        </div>
        {(saved === false && !fromFile) || editing ? (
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
              {/* A key that is being checked is saved when it works, so there is nothing to cancel then. */}
              {editing ? <button type="button" className="secondary-button" aria-disabled={saving} onClick={() => { if (saving) return; focusChange.current = true; setEditing(false); setKey(""); setError(""); }}>Cancel</button> : null}
            </div>
          </form>
        ) : null}
        <div id="grid-key-error" role={error ? "alert" : undefined} className={error ? "alert" : undefined} data-tone="error">{error}</div>
        <div ref={statusRef} tabIndex={-1} role="status" className="muted">{status}</div>
      </div>
    </section>
  );
}

function MatchText({ match }) {
  return (
    <span className="match-text">
      <strong>{match.official_map}: {match.teams[0]} {match.score[0]} : {match.score[1]} {match.teams[1]}</strong>
      <span className="muted">Map {match.ordinal}, {match.date}, {match.event}</span>
    </span>
  );
}

/** The official match of a recording, or of each of its maps when it shows several. */
export function MatchChoice({ batchId, source, onChosen }) {
  const found = source.official_match;
  if (!found) return null;
  const several = Boolean(found.maps?.length);
  const parts = matchParts(found).map((part) => (
    <PartMatch key={part.start_ms ?? "whole"} batchId={batchId} index={source.index} part={part} inReport={!several || found.in_report !== false} onChosen={onChosen} />
  ));
  return (
    <>
      {found.refused ? <p className="muted">When this batch ran: {found.refused}.</p> : null}
      {several ? <ol className="map-matches" aria-label="Maps in this recording">{parts}</ol> : parts}
    </>
  );
}

/** One official match, or why there is none, and the closest ones for a person to choose from. */
function PartMatch({ batchId, index, part, inReport, onChosen }) {
  const [chosen, setChosen] = React.useState("");
  const [sending, setSending] = React.useState(false);
  const [error, setError] = React.useState("");
  if (!part.reason && !part.match) return null;
  const { match, start_ms } = part;
  // Only a map beside others has a part of the recording.
  const several = start_ms !== undefined;
  const reason = part.reason?.replace(/\.$/, "");
  const span = several ? `${formatTime(start_ms)} to ${formatTime(part.end_ms)}` : "";
  const id = (row) => `${row.series_id}/${row.ordinal}`;
  const others = part.closest.filter((row) => !match || id(row) !== id(match));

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
        body: JSON.stringify({ source: index, series_id, ordinal: Number(ordinal), start_ms }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "The match was not saved. Try again.");
      onChosen(payload);
    } catch (caught) {
      setError(caught.message);
      setSending(false);
    }
  }

  const form = others.length ? (
    <form className="stack" onSubmit={choose} noValidate>
      <fieldset className="match-choice">
        <legend>{several ? `Which match does the map from ${span} show?` : "Which match does this recording show?"}</legend>
        {others.map((row) => (
          <label key={id(row)}>
            <input type="radio" name={`match-${index}-${start_ms ?? ""}`} value={id(row)} checked={chosen === id(row)} onChange={() => { setChosen(id(row)); setError(""); }} />
            <MatchText match={row} />
          </label>
        ))}
      </fieldset>
      {error ? <div role="alert" className="alert" data-tone="error">{error}</div> : null}
      <button type="submit" className="secondary-button" aria-disabled={sending}>{sending ? "Starting…" : "Use this match and analyze again"}</button>
    </form>
  ) : null;

  const where = several ? <h3 className="map-span">Map from {span}</h3> : null;
  const Box = several ? "li" : "div";
  if (!match) {
    return (
      <Box className="stack">
        {where}
        <p>{inReport ? "Not compared with the official record" : "Not in the report"}: {reason}.</p>
        {form}
      </Box>
    );
  }
  return (
    <Box className="stack">
      {where}
      <div>
        <p>{match.chosen_by === "person" ? "Official match, chosen by a person:" : "Official match, found by the app:"}</p>
        <MatchText match={match} />
      </div>
      {reason ? <p className="muted">When this batch ran: {reason}.</p> : null}
      {form ? (
        <details>
          <summary>Change match</summary>
          <div className="detail-body stack">
            <p className="muted">{several
              ? "The reports then use the match you choose for this map. The rounds read for the present match are replaced."
              : "The reports then use only the match you choose. The rounds read for the present match are replaced."}</p>
            {form}
          </div>
        </details>
      ) : null}
    </Box>
  );
}
