"use client";

import React from "react";
import { ClipToggle, ClipVideo } from "./clip";
import { changeToKeep, killText, placeOfCheck, questions, roundNow } from "./correction-state";
import { ChangeButton, killWithTeams, RoundForm, useCorrections } from "./corrections";
import { clipStartSeconds, clock } from "./page-state";
import { RoundLink } from "./round-link";

/** One round at a time that a count leaves out, with its clip beside the question. */
export function Questions({ kills: Kills }) {
  const { part, rounds } = useCorrections();
  const open = questions(part);
  const [passed, setPassed] = React.useState(() => new Set());
  const [current, setCurrent] = React.useState(() => open[0]?.id ?? null);
  const headingRef = React.useRef(null);
  const waiting = open.filter((row) => !passed.has(row.id));
  // The round stays until it is answered or skipped, also when somebody else answers it first.
  const question = open.find((row) => row.id === current);
  const round = rounds.get(current);
  if (!open.length && !round) return null;

  function goOn(from, now = open) {
    const done = new Set(passed).add(from);
    const at = now.findIndex((row) => row.id === from);
    const next = [...now.slice(at + 1), ...now.slice(0, Math.max(at, 0))].find((row) => !done.has(row.id));
    setPassed(done);
    setCurrent(next?.id ?? null);
    window.requestAnimationFrame(() => headingRef.current?.focus());
  }
  function answered(newPart) {
    if (!newPart) return;
    const now = questions(newPart);
    const still = now.find((row) => row.id === current);
    // An answer can lead to the next question about the same round.
    if (still && still.ask.join() !== question?.ask.join()) {
      window.requestAnimationFrame(() => headingRef.current?.focus());
      return;
    }
    goOn(current, now);
  }

  const heading = (text) => <h3 id="questions-heading" ref={headingRef} tabIndex={-1}>{text}</h3>;
  if (!round) {
    return (
      <section className="question" aria-labelledby="questions-heading">
        {heading("You have seen every open question")}
        <p className="muted">{open.length} {open.length === 1 ? "round is" : "rounds are"} still left out of a count.</p>
        <button type="button" className="secondary-button" onClick={() => { setPassed(new Set()); setCurrent(open[0].id); window.requestAnimationFrame(() => headingRef.current?.focus()); }}>Look at them again</button>
      </section>
    );
  }
  const ask = question?.ask ?? [];
  const fields = ask.filter((name) => name !== "kills");
  const others = waiting.filter((row) => row.id !== current).length;
  return (
    <section className="question" aria-labelledby="questions-heading">
      <div>
        <div className="section-label">The app is unsure{others ? `, ${others} more after this` : ""}</div>
        {heading(`Round ${round.round_number} on ${round.map_label}`)}
        <p>{question ? <>Left out of a count: {question.reasons.join("; ")}.</> : "This round is no longer left out."} <RoundLink row={round}>Open the round</RoundLink></p>
      </div>
      <div className="question-grid">
        <div className="stack">
          {question ? <ClipVideo key={question.clip} sha={question.clip} label={`round ${round.round_number} on ${round.map_label}`} /> : null}
          <p className="muted">The clip shows a part of the round. The round is in {round.recording} from {clock(round.live_start_ms ?? round.start_ms)} to {clock(round.resolution_ms ?? round.end_ms)}.</p>
        </div>
        <div className="stack">
          {fields.length || !question ? <RoundForm key={current} round={round} ask={question ? fields : undefined} onSaved={answered} /> : null}
          {ask.includes("kills") ? (
            <div className="stack">
              <strong>Are these all the kills of the round, and is each one right?</strong>
              <Kills round={round} onSaved={answered} />
            </div>
          ) : null}
          <div className="form-actions"><button type="button" className="secondary-button" onClick={() => goOn(current)}>{others ? "Skip this round" : "Skip"}</button></div>
        </div>
      </div>
    </section>
  );
}

/** Corrections that a new reading of the recording has put in doubt. */
export function CorrectionsToCheck({ elsewhere }) {
  const { part } = useCorrections();
  const headingRef = React.useRef(null);
  const items = part.corrections_to_check ?? [];
  if (!items.length) return null;
  // The answered line is gone, so the focus goes to what is left, or to the counts.
  const saved = () => window.requestAnimationFrame(() => (headingRef.current ?? elsewhere())?.focus());
  return (
    <section className="stack" aria-labelledby="to-check-heading">
      <div>
        <h3 id="to-check-heading" ref={headingRef} tabIndex={-1}>Corrections to check: {items.length}</h3>
        <p className="muted">They no longer clearly fit what the app reads or what the round shows.</p>
      </div>
      <ul className="check-list">{items.map((item) => <CheckItem key={`${item.map_game_id}:${item.key}`} item={item} onSaved={saved} />)}</ul>
    </section>
  );
}

function CheckItem({ item, onSaved }) {
  const { part } = useCorrections();
  const place = placeOfCheck(part, item);
  const keep = changeToKeep(item, place);
  const { round, kill } = place;
  // A correction without a round still has its map, and that is all that saving needs.
  const target = round ?? { map_game_id: item.map_game_id, round_number: null, state: item.state, kills: [], winner: null, side: null, target_team: "the scouted team", opponent: "the other team" };
  const label = `for ${item.map_label} at ${clock(Number(item.key.split(":")[1]))}`;
  return (
    <li className="claim check-item">
      <p><strong>{item.map_label}</strong>: {item.text}</p>
      {round ? <p className="muted">{kill ? `The report counts: ${killWithTeams(kill, round)}.` : `Round ${round.round_number} now: ${roundNow(round)}.`}</p> : null}
      <div className="form-actions">
        {keep ? <ChangeButton round={target} name={item.key} change={keep} saw={keep.complete ? round.state : item.state} label={label} onSaved={onSaved}>{keep.complete ? "The round is right, confirm it again" : "Keep it"}</ChangeButton> : null}
        <ChangeButton round={target} name={item.key} change={null} saw={item.state} label={label} onSaved={onSaved}>Take it back</ChangeButton>
        {kill ? <ClipToggle sha={kill.evidence_ids[0]} start={clipStartSeconds(kill)} name={killText(kill)} label={`${killText(kill)} at ${clock(kill.timestamp_ms)}`} /> : null}
        {round ? <RoundLink row={round}>Open round {round.round_number} to change it</RoundLink> : null}
      </div>
    </li>
  );
}
