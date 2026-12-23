"use client";

import React from "react";
import { ClipToggle, ClipVideo } from "./clip";
import {
  changeBack, changeToKeep, differenceIn, firstKillChoices, inRounds, killText, onlyThisChange, orderId, otherRecordings, placeOfCheck, questions, roundId, roundNow,
} from "./correction-state";
import { ChangeButton, killWithTeams, RoundForm, useCorrections } from "./corrections";
import { clipStartSeconds, clock } from "./page-state";
import { RoundLink } from "./round-link";

// Who cannot tell which kill came first is not asked again until the page is loaded again, also after a look at another page.
const cannotTell = new Set();

/** One round at a time that is not in every count, with its clip beside the question. */
export function Questions({ kills: Kills }) {
  const { part, rounds, drafts } = useCorrections();
  const open = questions(part, cannotTell);
  const [passed, setPassed] = React.useState(() => new Set());
  const [current, setCurrent] = React.useState(() => open[0]?.id ?? null);
  // What was asked last, so that a form with unsaved text stays when somebody else answers first.
  const [asked, setAsked] = React.useState(() => open[0]?.ask ?? []);
  const [last, setLast] = React.useState(null);
  const headingRef = React.useRef(null);
  const waiting = open.filter((row) => !passed.has(row.id));
  const question = open.find((row) => row.id === current);
  const round = rounds.get(current);
  if (!open.length && !round && !last && !passed.size) return null;

  const focusHeading = () => window.requestAnimationFrame(() => headingRef.current?.focus());
  function show(row) {
    setCurrent(row?.id ?? null);
    setAsked(row?.ask ?? []);
    focusHeading();
  }
  function goOn(from, now = open) {
    const done = new Set(passed).add(from);
    setPassed(done);
    show(now.find((row) => !done.has(row.id)));
  }
  function answered(newPart, what) {
    const after = newPart?.rounds.find((row) => roundId(row) === current);
    // With the state right after this answer, so that what somebody else says later is refused and not overwritten. When
    // somebody was in between, nobody here saw what an undo would take away.
    const isOwn = what && onlyThisChange(round, after, what.key, what.change);
    setLast(isOwn ? { round, saw: after.state, key: what.key, change: changeBack(round, what.key, what.change) } : null);
    if (!newPart) return;
    const now = questions(newPart, cannotTell);
    const still = now.find((row) => row.id === current);
    // What was typed for this round and is not saved keeps it here.
    if (drafts.ofRound(round)) return;
    // An answer can lead to the next question about the same round.
    if (still && still.ask.join() !== asked.join()) show(still);
    else goOn(current, now);
  }
  function leaveOrderOpen() {
    cannotTell.add(orderId(round));
    goOn(current, questions(part, cannotTell));
  }
  function tookBack(newPart) {
    const id = roundId(last.round);
    setLast(null);
    setPassed((before) => new Set([...before].filter((row) => row !== id)));
    if (drafts.ofRound(round ?? last.round) || !newPart) return;
    show(questions(newPart, cannotTell).find((row) => row.id === id) ?? { id: null });
  }

  const heading = (text) => <h3 id="questions-heading" ref={headingRef} tabIndex={-1}>{text}</h3>;
  const lastRound = last && rounds.get(roundId(last.round));
  const lastAnswer = lastRound ? (
    <div className="status-line">
      <span className="muted">You answered round {lastRound.round_number} on {lastRound.map_label}.</span>
      <ChangeButton round={lastRound} name={last.key} change={last.change} saw={last.saw} label={`for round ${lastRound.round_number} on ${lastRound.map_label}`} onSaved={tookBack}>Take that back</ChangeButton>
    </div>
  ) : null;
  if (!round) {
    return (
      <section className="question" aria-labelledby="questions-heading">
        {heading(open.length ? "You have seen every open question" : "No open questions")}
        {lastAnswer}
        {open.length ? (
          <>
            <p className="muted">{inRounds(open.length)} {open.length === 1 ? "is" : "are"} still not in every count.</p>
            <button type="button" className="secondary-button" onClick={() => { setPassed(new Set()); show(open[0]); }}>Look at them again</button>
          </>
        ) : null}
      </section>
    );
  }
  const ask = question?.ask ?? asked;
  const fields = ask.filter((name) => name === "winner" || name === "side");
  // The clip of the first of these kills shows the moment that is asked about.
  const clip = question && ((ask.includes("first") && firstKillChoices(round)[0]?.evidence_ids[0]) || question.clip);
  const others = waiting.filter((row) => row.id !== current).length;
  const differences = question ? (round.official?.differences ?? []).filter((text) => ask.includes(differenceIn(text))) : [];
  const twins = question && !differences.length ? otherRecordings(round, part) : [];
  return (
    <section className="question" aria-labelledby="questions-heading">
      <div>
        <div className="section-label">Help the app: {inRounds(others + 1)}</div>
        {heading(`Round ${round.round_number} on ${round.map_label}`)}
        <p>{question ? <>Not in every count: {question.reasons.join("; ")}.</> : "This round is in every count now, or somebody has answered this."} <RoundLink row={round}>Open the round</RoundLink></p>
        {differences.map((text) => <p key={text}>{text}.</p>)}
        {twins.map((other) => <p key={other.map_game_id}>In {other.recording}: {roundNow(other)}.</p>)}
        {lastAnswer}
      </div>
      <div className="question-grid">
        <div className="stack">
          {question ? <ClipVideo key={clip} sha={clip} label={`round ${round.round_number} on ${round.map_label}`} /> : null}
          <p className="muted">The clip shows a part of the round. The round is in {round.recording} from {clock(round.live_start_ms ?? round.start_ms)} to {clock(round.resolution_ms ?? round.end_ms)}.</p>
        </div>
        <div className="stack">
          {fields.length ? <RoundForm key={current} round={round} ask={fields} onSaved={answered} /> : null}
          {question && ask.includes("first") ? <FirstKillQuestion key={current} round={round} onSaved={answered} onCannotTell={leaveOrderOpen} /> : null}
          {ask.includes("kills") ? (
            <div className="stack">
              <strong>Are these all the kills of the round, and is each one right?</strong>
              <Kills key={current} round={round} onSaved={answered} />
            </div>
          ) : null}
          <div className="form-actions"><button type="button" className="secondary-button" onClick={() => goOn(current)}>{others ? "Skip this round" : "Skip"}</button></div>
        </div>
      </div>
    </section>
  );
}

/** Which of these kills came first? One press is the answer. */
function FirstKillQuestion({ round, onSaved, onCannotTell }) {
  return (
    <div className="stack">
      <strong>Which kill came first?</strong>
      <p className="muted">The time of a kill can be some seconds late here, so the times do not say.</p>
      <ul className="kill-list" aria-label={`Kills that can have been first in round ${round.round_number}`}>
        {firstKillChoices(round).map((kill) => (
          <li key={kill.id} className="kill-row">
            <span className="mono muted">{clock(kill.timestamp_ms)}</span>
            <span>{killWithTeams(kill, round)}</span>
            <ClipToggle sha={kill.evidence_ids[0]} start={clipStartSeconds(kill)} name={killText(kill)} label={`${killText(kill)} at ${clock(kill.timestamp_ms)}`} />
            <ChangeButton round={round} name={round.key} change={{ first: kill.key }} label={`: ${killText(kill)}`} inRow onSaved={onSaved}>This one</ChangeButton>
          </li>
        ))}
      </ul>
      <div className="form-actions"><button type="button" className="secondary-button" onClick={onCannotTell}>I can’t tell</button></div>
    </div>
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
        <ChangeButton round={target} name={item.key} change={item.about === "first" ? { first: null } : null} saw={item.state} label={label} onSaved={onSaved}>Take it back</ChangeButton>
        {kill ? <ClipToggle sha={kill.evidence_ids[0]} start={clipStartSeconds(kill)} name={killText(kill)} label={`${killText(kill)} at ${clock(kill.timestamp_ms)}`} /> : null}
        {round ? <RoundLink row={round}>Open round {round.round_number} to change it</RoundLink> : null}
      </div>
    </li>
  );
}
