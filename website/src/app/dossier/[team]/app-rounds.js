"use client";

import Link from "next/link";
import React from "react";
import { ClipToggle } from "./clip";
import { confirmation, killText, mapsToReadAgain, roundId, withoutNewKinds } from "./correction-state";
import {
  ChangeButton, CorrectionsProvider, draftId, KillCorrection, KillForm, RoundCorrection, RoundForm, useCorrections, useDraft,
} from "./corrections";
import { Counts } from "./counts";
import { Findings } from "./findings";
import {
  clipStartSeconds, clock, isPartlyRead, killCountText, mapGroups, missingLines, noKillsReason, recordingNotes, roundTimesText, scoreText, winnerText,
} from "./page-state";
import { CorrectionsToCheck, Questions } from "./questions";
import { roundAnchorId, RoundLink } from "./round-link";
import { PlantMark, Spike } from "./spike";
import { unknownPlantsText } from "@/lib/spike-facts";

function list(value) {
  return Array.isArray(value) ? value : [];
}

function Notices({ values, title = "Unknown" }) {
  return values.length ? <div className="alert" data-tone="warning"><strong>{title}</strong><ul className="plain-list">{values.map((text) => <li key={text}>{text}</li>)}</ul></div> : null;
}

function KillRow({ kill, round, canCorrect, isGone, setHeld, onSaved }) {
  const [typed] = useDraft(draftId(round, kill.key));
  const isTyped = Object.keys(typed).length > 0;
  const [editing, setEditing] = React.useState(isTyped);
  // A form that comes back with its text does not take the focus.
  const [pressed, setPressed] = React.useState(false);
  const editRef = React.useRef(null);
  const text = killText(kill);
  const team = (role) => <span className="muted">({role ? round[role] : "team unknown"})</span>;
  function edit(open) {
    setEditing(open);
    setPressed(open);
    setHeld(kill, open || isTyped);
  }
  function close(part, what) {
    setEditing(false);
    setHeld(kill, false);
    window.requestAnimationFrame(() => editRef.current?.focus());
    if (part) onSaved(part, what);
  }
  return (
    <li className="kill-row">
      <span className="mono muted">{clock(kill.timestamp_ms)}</span>
      {isGone ? <span className="muted">You were correcting: {text}</span> : (
        <span><strong>{kill.killer || "Unknown player"}</strong> {team(kill.killer_team)} killed <strong>{kill.victim || "an unknown player"}</strong> {team(kill.victim_team)}</span>
      )}
      <ClipToggle sha={kill.evidence_ids[0]} start={clipStartSeconds(kill)} name={text} label={`${text} at ${clock(kill.timestamp_ms)}`} />
      {canCorrect ? (
        <button ref={editRef} type="button" className="secondary-button kill-edit" aria-expanded={editing} onClick={() => edit(!editing)}>
          Correct<span className="sr-only"> {text}</span>{isTyped && !editing ? <span className="muted"> (not saved)</span> : null}
        </button>
      ) : null}
      {kill.corrected && !isGone ? <div className="full-row"><KillCorrection kill={kill} round={round} onSaved={close} /></div> : null}
      {editing ? <div className="full-row"><KillForm round={round} kill={kill} isGone={isGone} autoFocus={pressed} onSaved={close} onCancel={() => close()} /></div> : null}
    </li>
  );
}

/** The kills of a round with everything a person can say about them. */
function RoundKills({ round, onSaved }) {
  const { drafts } = useCorrections();
  const [typed] = useDraft(draftId(round, "new"));
  const isTyped = Object.keys(typed).length > 0;
  const [adding, setAdding] = React.useState(isTyped);
  const [pressed, setPressed] = React.useState(false);
  // The kills with an open form. Their rows stay when somebody else takes the kill out of the round.
  const [held, setHeldKills] = React.useState(() => new Map(drafts.killsOf(round).map((kill) => [kill.id, kill])));
  const setHeld = (kill, on) => setHeldKills((before) => {
    const next = new Map(before);
    if (on) next.set(kill.id, kill);
    else next.delete(kill.id);
    return next;
  });
  const shown = new Set(round.kills.map((kill) => kill.id));
  const kills = [...round.kills, ...[...held.values()].filter((kill) => !shown.has(kill.id))].sort((a, b) => a.timestamp_ms - b.timestamp_ms);
  // A kill with an open form says itself that it did not happen.
  const rejected = list(round.rejected_kills).filter((row) => !kills.some((kill) => kill.key === row.key));
  const addRef = React.useRef(null);
  const canCorrect = Boolean(round.key);
  function close(part, what) {
    setAdding(false);
    saved(part, what);
  }
  // The button that was used can be gone, so the focus stays in the round.
  function saved(part, what) {
    window.requestAnimationFrame(() => addRef.current?.focus());
    if (part) onSaved?.(part, what);
  }
  const unsaved = () => (drafts.ofRound(round) ? "Something you typed for this round is not saved. Save it or cancel it first." : null);
  return (
    <div className="stack">
      {kills.length ? (
        <ol className="kill-list" aria-label={`Kills in round ${round.round_number}`}>
          {kills.map((kill) => <KillRow key={kill.id} kill={kill} round={round} canCorrect={canCorrect} isGone={!shown.has(kill.id)} setHeld={setHeld} onSaved={(part, what) => onSaved?.(part, what)} />)}
        </ol>
      ) : <div className="empty-state">{round.reviewed ? "A person confirmed that this round has no kills." : "The app read no kills in this round. There may have been some."}</div>}
      {rejected.length ? (
        <ul className="kill-list" aria-label={`Kills that did not happen in round ${round.round_number}`}>
          {rejected.map((kill) => (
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
          {round.reviewed ? null : <ChangeButton round={round} name={round.key} change={confirmation(round)} refuse={unsaved} label={`in round ${round.round_number}, no kill is missing`} onSaved={saved}>Everything here is right</ChangeButton>}
          <button ref={addRef} type="button" className="secondary-button" aria-expanded={adding} onClick={() => { setAdding(!adding); setPressed(!adding); }}>Add a missed kill<span className="sr-only"> to round {round.round_number}</span>{isTyped && !adding ? <span className="muted"> (not saved)</span> : null}</button>
          {round.reviewed ? null : <span className="muted">“Right” also means that no kill is missing.</span>}
        </div>
      ) : null}
      {adding ? <KillForm round={round} autoFocus={pressed} onSaved={close} onCancel={() => close()} /> : null}
    </div>
  );
}

function RoundBadges({ round }) {
  return (
    <span className="status-line">
      {round.official?.differences.length ? <span className="status-badge" data-status="failed">Differs</span> : null}
      {round.reviewed ? <span className="status-badge" data-status="ready">Confirmed</span> : round.corrected ? <span className="status-badge">Corrected</span> : null}
      {isPartlyRead(round) ? <span className="status-badge" data-status="unknown">Partly read</span> : null}
    </span>
  );
}

function AppRoundCard({ round, isSpikeSaidForMap }) {
  const { clips, setPlaying } = useCorrections();
  const [typed] = useDraft(draftId(round, round.key));
  const isTyped = Object.keys(typed).length > 0;
  const [editing, setEditing] = React.useState(isTyped);
  const editRef = React.useRef(null);
  const clip = clips.get(roundId(round));
  function close() {
    setEditing(false);
    window.requestAnimationFrame(() => editRef.current?.focus());
  }
  return (
    <details id={roundAnchorId(round)} className="round-card app-round" onToggle={(event) => { if (!event.currentTarget.open && event.currentTarget.querySelector("video")) setPlaying(null); }}>
      <summary>
        <span className="status-line">
          <strong>Round {round.round_number}</strong>
          <span className="status-badge">{round.side || "Side unknown"}</span>
        </span>
        <span>{winnerText(round)}</span>
        <span className="app-round-score">{scoreText(round)}<PlantMark round={round} /></span>
        <span className="muted">{killCountText(round.kills)}</span>
        <RoundBadges round={round} />
      </summary>
      {/* Always in the page, so that the browser finds and prints the text of a closed round. */}
        <div className="detail-body stack">
          <p className="muted">{round.side ? `${round.target_team} on ${round.side}. ` : "Side unknown. "}{roundTimesText(round)}</p>
          <Spike round={round} isSaidForMap={isSpikeSaidForMap} />
          {round.key ? <RoundCorrection round={round} onSaved={close} /> : null}
          {round.official?.differences.length ? (
            <div className="alert" data-tone="warning">
              <strong>{round.corrected
                ? "This round still differs from the official record. What a person said is counted."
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
                {round.key ? <button ref={editRef} type="button" className="secondary-button kill-edit" aria-expanded={editing} onClick={() => setEditing(!editing)}>Correct winner or side<span className="sr-only"> of round {round.round_number}</span>{isTyped && !editing ? <span className="muted"> (not saved)</span> : null}</button> : null}
                {editing ? <div className="full-row"><RoundForm round={round} onSaved={close} onCancel={close} /></div> : null}
              </li>
            </ul>
          ) : null}
          <RoundKills round={round} />
        </div>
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
function ReadAgain({ map }) {
  const [state, setState] = React.useState({ step: "ask", message: "" });
  const busy = React.useRef(false);
  const statusRef = React.useRef(null);
  async function start() {
    if (busy.current) return;
    busy.current = true;
    setState({ step: "starting", message: "" });
    try {
      const response = await fetch("/api/workflow/readings/newer-reader", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ map_game_id: Number(map.map_game_id) }),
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
        <strong>A newer version of the reader exists for {map.map_label}.</strong>
        <div>It reads the whole recording again, which can take a while. Your corrections stay. Any that no longer fit are listed here to check.</div>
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
export function AppRounds({ part: whole, reload }) {
  const { part, left } = React.useMemo(() => withoutNewKinds(whole), [whole]);
  const again = mapsToReadAgain(part);
  const { matched, unmatched } = mapGroups(part);
  const maps = [...matched, ...unmatched].map((rounds) => ({ rounds, noKills: noKillsReason(part, rounds) }));
  const countsRef = React.useRef(null);
  const headingRef = React.useRef(null);
  const toCheck = list(part.corrections_to_check).map((row) => `${row.map_label}: ${row.text}`);
  const notices = list(part.unknowns).filter((text) => !maps.some((map) => map.noKills === text) && !toCheck.includes(text));
  const showMap = ({ rounds, noKills }) => {
    const [first] = rounds;
    const kills = rounds.reduce((total, round) => total + round.kills.length, 0);
    const unknownPlants = unknownPlantsText(rounds);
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
        {again.filter((map) => map.map_game_id === first.map_game_id).map((map) => <ReadAgain key={map.map_game_id} map={map} />)}
        {unknownPlants ? <p className="muted">{unknownPlants}</p> : null}
        <MissingOnMap rounds={rounds} />
        <div className="app-round-list">
          {rounds.map((round) => <AppRoundCard key={round.round_number} round={round} isSpikeSaidForMap={Boolean(unknownPlants)} />)}
        </div>
      </article>
    );
  };
  return (
    <section id="app-rounds" className="panel dossier-section" aria-labelledby="app-rounds-heading">
      <div className="panel-header"><div className="section-label">Read from the recording</div><h2 id="app-rounds-heading" ref={headingRef} tabIndex={-1}>Rounds read by the app</h2></div>
      <CorrectionsProvider part={part} reload={reload}>
        <div className="panel-body stack app-rounds-body">
          {part.rounds.length ? (
            <div className="alert" data-tone="warning">The app read these rounds from the recording. Nobody has checked them, except where it says so. Watch the clip before you rely on a kill. Only this part of the report counts them.</div>
          ) : null}
          {left ? <div className="alert" data-tone="warning">{left === 1 ? "One count or finding is" : `${left} counts or findings are`} from a newer version of the app and not shown here. Update this app to see {left === 1 ? "it" : "them"}.</div> : null}
          <Counts claims={part.claims} team={matched[0]?.[0].target_team} headingRef={countsRef} />
          <Questions kills={RoundKills} />
          <CorrectionsToCheck elsewhere={() => countsRef.current ?? headingRef.current} />
          <Findings findings={part.findings} />
          <Notices values={[...new Set([...notices, ...recordingNotes(part)])]} />
          {again.filter((map) => !maps.some(({ rounds: [first] }) => first.map_game_id === map.map_game_id)).map((map) => <ReadAgain key={map.map_game_id} map={map} />)}
          {maps.slice(0, matched.length).map(showMap)}
          {unmatched.length ? (
            <section className="stack" aria-labelledby="unmatched-heading">
              <div>
                <h3 id="unmatched-heading">Match not known</h3>
                <p className="muted">{matched.length ? `${part.unknown_match.text} ` : ""}These maps are not counted together with official ones.</p>
              </div>
              <Counts claims={part.unknown_match.claims} team={unmatched[0][0].target_team} headingRef={matched.length ? undefined : countsRef} />
              {maps.slice(matched.length).map(showMap)}
            </section>
          ) : null}
          <CorrectedBy />
        </div>
      </CorrectionsProvider>
    </section>
  );
}
