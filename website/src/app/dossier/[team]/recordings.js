"use client";

import React from "react";
import { mapsText, recordingsSummary, STATES } from "@/lib/recordings-state";

const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric" });

/** The way back to the list from any part of the page. It opens the list, because a closed one shows no button. */
export function RecordingsLink() {
  return <a href="#recordings" onClick={() => { document.getElementById("recordings").open = true; }}>Recordings</a>;
}

/** Every recording of this report, with one button each that leaves it out or takes it back. */
export function Recordings({ rows, team, window: metaWindow, reload }) {
  const [saving, setSaving] = React.useState(null);
  const [failure, setFailure] = React.useState(null);
  const [said, setSaid] = React.useState("");
  // An older app sends no list.
  if (rows === undefined) return null;
  if (rows === null) return <div className="alert" data-tone="warning">The recordings of this report cannot be listed, because something saved about them cannot be read. The report itself is not affected.</div>;

  const choose = async (row) => {
    // A second click while the first one is saved changes nothing.
    if (saving !== null) return;
    setSaving(row.source_id);
    setFailure(null);
    setSaid("");
    const left = !row.left_out;
    try {
      const response = await fetch("/api/workflow/recordings/left-out", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_team: team, meta_window_id: metaWindow, source_id: row.source_id, left_out: left }),
      });
      const answer = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof answer.detail === "string" ? answer.detail : "Your choice was not saved. Try again.");
    } catch (error) {
      setFailure({ id: row.source_id, text: error instanceof TypeError ? "The app did not answer, so it is not known whether your choice was saved. Reload the page to see it." : error.message });
      setSaving(null);
      return;
    }
    try {
      await reload();
      setSaid(left ? `${row.name} is left out. Nothing was deleted.` : `${row.name} is no longer left out.`);
    } catch {
      setFailure({ id: row.source_id, text: "Your choice was saved, but the report could not be loaded again. Reload the page to see it." });
    }
    setSaving(null);
  };

  return (
    <details className="panel recordings" id="recordings" style={{ scrollMarginTop: "8rem" }}>
      <summary><h2>Recordings</h2><span className="muted">{recordingsSummary(rows)}</span></summary>
      <div className="panel-body stack">
        <p className="muted">Leaving a recording out takes it out of every count and list on this page. Nothing is deleted, and you can take it back at any time.</p>
        <ul className="recording-list">
          {rows.map((row) => {
            const state = STATES[row.state] || { word: "State unknown", tone: "unknown" };
            const busy = saving === row.source_id && saving !== null;
            return (
              <li key={row.source_id ?? row.name}>
                <div className="stack">
                  <div className="status-line"><strong>{row.name}</strong><span className="status-badge" data-status={state.tone}>{state.word}</span></div>
                  <div className="muted">{row.maps.length ? `${mapsText(row.maps)} · ` : ""}Added {DAY.format(row.added_at_ms)}</div>
                  {row.text === `${state.word}.` ? null : <div>{row.text}</div>}
                  {failure && failure.id === row.source_id ? <div role="alert" className="alert" data-tone="error">{failure.text}</div> : null}
                </div>
                {row.source_id === null ? null : (
                  <button type="button" className="secondary-button" aria-disabled={saving !== null} aria-label={`${row.left_out ? "Take back" : "Leave out"} ${row.name}`} onClick={() => choose(row)}>
                    {busy ? "Saving…" : row.left_out ? "Take back" : "Leave out"}
                  </button>
                )}
              </li>
            );
          })}
        </ul>
        <div role="status" className="muted">{said}</div>
      </div>
    </details>
  );
}
