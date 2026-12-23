"use client";

import Link from "next/link";
import React from "react";
import { ClipToggle } from "./clip";
import { hasNewerReader, killText, roundId } from "./correction-state";
import { ChangeButton, CorrectionsProvider, KillCorrection, KillForm, RoundCorrection, RoundForm, useCorrections } from "./corrections";
import { Counts } from "./counts";
import { Findings } from "./findings";
import {
  clipStartSeconds, clock, isPartlyRead, killCountText, missingLines, noKillsReason, roundsByMap, roundTimesText, scoreText, winnerText,
} from "./page-state";
import { CorrectionsToCheck, Questions } from "./questions";
import { roundAnchorId, RoundLink } from "./round-link";

function list(value) {
  return Array.isArray(value) ? value : [];
}

function Notices({ values, title = "Unknown" }) {
  return values.length ? <div className="alert" data-tone="warning"><strong>{title}</strong><ul className="plain-list">{values.map((text) => <li key={text}>{text}</li>)}</ul></div> : null;
}

function KillRow({ kill, round, canCorrect, onSaved }) {
  const [editing, setEditing] = React.useState(false);
  const rowRef = React.useRef(null);
  const editRef = React.useRef(null);
  const text = killText(kill);
  const team = (role) => <span className="muted">({role ? round[role] : "team unknown"})</span>;
  function close(part) {
    setEditing(false);
    window.requestAnimationFrame(() => (editRef.current ?? rowRef.current)?.focus());
    if (part) onSaved?.(part);
  }
  return (
    <li ref={rowRef} className="kill-row" tabIndex={-1}>
      <span className="mono muted">{clock(kill.timestamp_ms)}</span>
      <span><strong>{kill.killer || "Unknown player"}</strong> {team(kill.killer_team)} killed <strong>{kill.victim || "an unknown player"}</strong> {team(kill.victim_team)}</span>
      <ClipToggle sha={kill.evidence_ids[0]} start={clipStartSeconds(kill)} name={text} label={`${text} at ${clock(kill.timestamp_ms)}`} />
      {canCorrect ? (
        <button ref={editRef} type="button" className="secondary-button kill-edit" aria-expanded={editing} onClick={() => setEditing(!editing)}>
          Correct<span className="sr-only"> {text}</span>
        </button>
      ) : null}
      {kill.corrected ? <div className="full-row"><KillCorrection kill={kill} round={round} onSaved={close} /></div> : null}
      {editing ? <div className="full-row"><KillForm round={round} kill={kill} onSaved={close} onCancel={() => close()} /></div> : null}
    </li>
  );
}

/** The kills of a round with everything a person can say about them. */
function RoundKills({ round, onSaved }) {
  const [adding, setAdding] = React.useState(false);
  const addRef = React.useRef(null);
  const canCorrect = Boolean(round.key);
  function close(part) {
    setAdding(false);
    window.requestAnimationFrame(() => addRef.current?.focus());
    if (part) onSaved?.(part);
  }
  // The button is gone after it was used, so the focus stays in the round.
  const saved = (part) => {
    window.requestAnimationFrame(() => addRef.current?.focus());
    if (part) onSaved?.(part);
  };
  return (
    <div className="stack">
      {round.kills.length ? (
        <ol className="kill-list" aria-label={`Kills in round ${round.round_number}`}>
          {round.kills.map((kill) => <KillRow key={kill.id} kill={kill} round={round} canCorrect={canCorrect} onSaved={onSaved} />)}
        </ol>
      ) : <div className="empty-state">{round.reviewed ? "A person confirmed that this round has no kills." : "The app read no kills in this round. There may have been some."}</div>}
      {list(round.rejected_kills).length ? (
        <ul className="kill-list" aria-label={`Kills that did not happen in round ${round.round_number}`}>
          {round.rejected_kills.map((kill) => (
            <li key={kill.key} className="kill-row">
              <span className="mono muted">{clock(kill.time_ms)}</span>
              <span className="muted">Not counted. The app had read: {killText(kill)}. A person said that this did not happen.</span>
              <ChangeButton round={round} name={kill.key} change={null} label={`for ${killText(kill)}`} onSaved={saved}>Undo</ChangeButton>
            </li>
          ))}
        </ul>
      ) : null}
      {canCorrect ? (
        <div className="form-actions">
          {round.reviewed ? null : <ChangeButton round={round} name={round.key} change={{ complete: true }} label={`Round ${round.round_number}.`} onSaved={saved}>This round is right and no kill is missing</ChangeButton>}
          <button ref={addRef} type="button" className="secondary-button" aria-expanded={adding} onClick={() => setAdding(!adding)}>Add a missed kill<span className="sr-only"> to round {round.round_number}</span></button>
        </div>
      ) : null}
      {adding ? <KillForm round={round} onSaved={close} onCancel={() => close()} /> : null}
    </div>
  );
}

function RoundBadges({ round }) {
  return (
    <span className="status-line">
      {round.official?.differences.length && !round.corrected ? <span className="status-badge" data-status="failed">Differs</span> : null}
      {round.reviewed ? <span className="status-badge" data-status="ready">Confirmed</span> : round.corrected ? <span className="status-badge">Corrected</span> : null}
      {isPartlyRead(round) ? <span className="status-badge" data-status="unknown">Partly read</span> : null}
    </span>
  );
}

function AppRoundCard({ round }) {
  const { clips } = useCorrections();
  const [open, setOpen] = React.useState(false);
  const [editing, setEditing] = React.useState(false);
  const editRef = React.useRef(null);
  const clip = clips.get(roundId(round));
  function close() {
    setEditing(false);
    window.requestAnimationFrame(() => editRef.current?.focus());
  }
  return (
    <details id={roundAnchorId(round)} className="round-card app-round" onToggle={(event) => { if (event.target === event.currentTarget) setOpen(event.currentTarget.open); }}>
      <summary>
        <span className="status-line">
          <strong>Round {round.round_number}</strong>
          <span className="status-badge">{round.side || "Side unknown"}</span>
        </span>
        <span>{winnerText(round)}</span>
        <span className="app-round-score">{scoreText(round)}</span>
        <span className="muted">{killCountText(round.kills)}</span>
        <RoundBadges round={round} />
      </summary>
      {open ? (
        <div className="detail-body stack">
          <p className="muted">{round.side ? `${round.target_team} on ${round.side}. ` : "Side unknown. "}{roundTimesText(round)}</p>
          {round.key ? <RoundCorrection round={round} onSaved={close} /> : null}
          {round.official?.differences.length ? (
            <div className="alert" data-tone={round.corrected ? undefined : "warning"}>
              <strong>{round.corrected
                ? "What the app had read differs from the official record. A person has corrected this round since."
                : "This round differs from the official record. Nothing was changed."}</strong>
              <ul className="plain-list">{round.official.differences.map((text) => <li key={text}>{text}.</li>)}</ul>
            </div>
          ) : null}
          <Notices values={round.unknowns} />
          {clip || round.key ? (
            <ul className="kill-list">
              <li className="kill-row">
                <span className="kill-wide">{clip ? "A clip of this round" : "This round has no clip of its own"}</span>
                {clip ? <ClipToggle sha={clip} name={`round ${round.round_number}`} label={`round ${round.round_number} on ${round.map_label}`} /> : null}
                {round.key ? <button ref={editRef} type="button" className="secondary-button kill-edit" aria-expanded={editing} onClick={() => setEditing(!editing)}>Correct winner or side<span className="sr-only"> of round {round.round_number}</span></button> : null}
                {editing ? <div className="full-row"><RoundForm round={round} onSaved={close} onCancel={close} /></div> : null}
              </li>
            </ul>
          ) : null}
          <RoundKills round={round} />
        </div>
      ) : null}
    </details>
  );
}

function MissingOnMap({ rounds }) {
  const lines = missingLines(rounds);
  if (!lines.length) return null;
  return (
    <details className="claim missing-on-map">
      <summary><strong>What may be missing on {rounds[0].map_label}</strong></summary>
      <ul className="plain-list">
        {lines.map((line) => (
          <li key={line.key}>
            {line.text}: {line.rounds.length === 1 ? "round" : "rounds"}{" "}
            <span className="round-links">
              {line.rounds.map((round) => (
                <RoundLink key={round.round_number} row={round}><span className="sr-only">Round </span>{round.round_number}</RoundLink>
              ))}
            </span>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** Reads the recording of a corrected map again, after saying what that means. */
function ReadAgain({ round }) {
  const [state, setState] = React.useState({ step: "ask", message: "" });
  const busy = React.useRef(false);
  const statusRef = React.useRef(null);
  async function start() {
    if (busy.current) return;
    busy.current = true;
    setState({ step: "starting", message: "" });
    try {
      const response = await fetch("/api/workflow/readings/newer-reader", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ map_game_id: Number(round.map_game_id) }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "The recording is not being read again. Try again.");
      setState({ step: "started", message: "" });
      window.requestAnimationFrame(() => statusRef.current?.focus());
    } catch (caught) {
      setState({ step: "ask", message: caught instanceof TypeError || caught instanceof SyntaxError ? "The app did not answer. Look at your batches on the home page before you try again." : caught.message });
    } finally {
      busy.current = false;
    }
  }
  if (state.step === "started") {
    return <div ref={statusRef} tabIndex={-1} role="status" className="alert">The recording is being read again. The batch on the <Link href="/">home page</Link> shows how far it is. Reload this report when it is done.</div>;
  }
  return (
    <div className="alert stack">
      <div>
        <strong>A newer version of the reader exists for {round.map_label}.</strong>
        <div>It reads the whole recording {round.recording} again, which can take a while. Your corrections stay. Any that no longer fit are listed here to check.</div>
      </div>
      {state.message ? <div role="alert" className="alert" data-tone="error">{state.message}</div> : null}
      <div className="form-actions"><button type="button" className="secondary-button" aria-disabled={state.step === "starting"} onClick={start}>{state.step === "starting" ? "Starting…" : "Read again with the newest reader"}</button></div>
    </div>
  );
}

function CorrectedBy() {
  const { name, askName } = useCorrections();
  if (!name) return null;
  return <p className="muted">Corrections are saved as {name}. <button type="button" className="text-button" onClick={askName}>Change name</button></p>;
}

/** The part of a report about the rounds that the app read itself: counts, open questions, and every round. */
export function AppRounds({ part, reload }) {
  const maps = roundsByMap(part.rounds).map((rounds) => ({ rounds, noKills: noKillsReason(part, rounds) }));
  const countsRef = React.useRef(null);
  const headingRef = React.useRef(null);
  const toCheck = list(part.corrections_to_check).map((row) => `${row.map_label}: ${row.text}`);
  const notices = list(part.unknowns).filter((text) => !maps.some((map) => map.noKills === text) && !toCheck.includes(text));
  return (
    <section id="app-rounds" className="panel dossier-section" aria-labelledby="app-rounds-heading">
      <div className="panel-header"><div className="section-label">Read from the recording</div><h2 id="app-rounds-heading" ref={headingRef} tabIndex={-1}>Rounds read by the app</h2></div>
      <CorrectionsProvider part={part} reload={reload}>
        <div className="panel-body stack app-rounds-body">
          {part.rounds.length ? (
            <div className="alert" data-tone="warning">The app read these rounds from the recording. Nobody has checked them, except where it says so. Watch the clip before you rely on a kill. Only this part of the report counts them.</div>
          ) : null}
          <Counts claims={part.claims} team={part.rounds[0]?.target_team} headingRef={countsRef} />
          <Questions kills={RoundKills} />
          <CorrectionsToCheck elsewhere={() => countsRef.current ?? headingRef.current} />
          <Findings findings={part.findings} />
          <Notices values={notices} />
          {maps.map(({ rounds, noKills }) => {
            const [first] = rounds;
            const kills = rounds.reduce((total, round) => total + round.kills.length, 0);
            const official = list(part.official_record).find((row) => row.map_game_id === first.map_game_id);
            return (
              <article key={first.map_game_id} className="stack">
                <div>
                  <h3>{first.map_label}: {first.target_team} vs {first.opponent}</h3>
                  <p className="muted">{rounds.length} {rounds.length === 1 ? "round" : "rounds"}, {killCountText(Array(kills).fill(null)).toLowerCase()}. Times are positions in {first.recording}.</p>
                </div>
                {noKills ? <div className="alert" data-tone="warning">{noKills}</div> : null}
                {official ? (
                  <div className="alert" data-tone={official.complete ? undefined : "warning"}>
                    <strong>{official.text}</strong>
                    <div>{official.teams.join(" vs ")}, {official.event}, {official.date}</div>
                  </div>
                ) : null}
                {hasNewerReader(part, first.map_label) ? <ReadAgain round={first} /> : null}
                <MissingOnMap rounds={rounds} />
                <div className="app-round-list">
                  {rounds.map((round) => <AppRoundCard key={round.round_number} round={round} />)}
                </div>
              </article>
            );
          })}
          <CorrectedBy />
        </div>
      </CorrectionsProvider>
    </section>
  );
}
