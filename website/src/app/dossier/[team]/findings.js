"use client";

import React from "react";
import { RoundRefs } from "./clip";
import { whyNothing } from "./correction-state";
import { RoundLink } from "./round-link";

const TELL_STATUS = { candidate_tell: "unknown", confirmed_tell: "ready" };

function reviewedText(finding) {
  return `Reviewed by a person: ${finding.reviewed} of these rounds. The same as in the official record: ${finding.agrees}.`;
}

function Finding({ finding, rounds, highlight }) {
  const [open, setOpen] = React.useState(false);
  const refs = (list) => list.map((index) => rounds[index]);
  const groups = [
    [finding.unit === "deaths" ? "Rounds with one of them" : "For it", refs(finding.rounds)], ["Against it", refs(finding.against)],
    ...finding.left_out.map((row) => [`Not counted, ${row.reason}`, refs(row.rounds)]),
  ].filter(([, list]) => list.length);
  const toConfirm = refs(finding.to_confirm);
  return (
    <li className="claim finding">
      <div className="finding-text">
        {finding.label ? <span className="status-badge" data-status={TELL_STATUS[finding.tell]}>{finding.label}</span> : null}
        <p className="finding-sentence">{finding.sentence}</p>
        <p>{finding.sureness}</p>
        {finding.comparison ? <p className="muted">{finding.comparison}</p> : null}
        <p className="muted">{finding.checked || reviewedText(finding)}</p>
        {finding.suggestion ? <p className="finding-suggestion">{finding.suggestion}</p> : null}
        {highlight && toConfirm.length ? (
          <p>
            To confirm:{" "}
            <span className="round-links">{toConfirm.map((row) => <RoundLink key={`${row.map_game_id}:${row.round_number}`} row={row}>{row.official_map} {row.round_number}</RoundLink>)}</span>
          </p>
        ) : null}
      </div>
      {groups.length ? (
        <details onToggle={(event) => setOpen(event.currentTarget.open)}>
          <summary>{finding.count} of {finding.out_of} {finding.unit}, on {finding.maps} {finding.maps === 1 ? "map" : "maps"}<span className="sr-only">: show the rounds behind “{finding.sentence}”</span></summary>
          {open ? <div className="detail-body stack">{groups.map(([title, list]) => <section key={title}><h4>{title}: {list.length} {list.length === 1 ? "round" : "rounds"}</h4><RoundRefs rows={list} withMap link={RoundLink} /></section>)}</div> : null}
        </details>
      ) : null}
    </li>
  );
}

function Group({ title, list, rounds }) {
  const [open, setOpen] = React.useState(false);
  return (
    <details className="claim" onToggle={(event) => { if (event.target === event.currentTarget) setOpen(event.currentTarget.open); }}>
      <summary><strong>{title}</strong> <span className="muted">{list.length} {list.length === 1 ? "finding" : "findings"}</span></summary>
      {open ? <div className="detail-body"><ul className="finding-list">{list.map((row) => <Finding key={row.id} finding={row} rounds={rounds} />)}</ul></div> : null}
    </details>
  );
}

/** What stands out in these rounds, and everything else behind one click. */
export function Findings({ findings }) {
  if (!findings || !(findings.highlights.length || findings.others.length || findings.why_none)) return null;
  // What the report says in full about why nothing stands out, and what no round answers.
  const more = [...(findings.highlights.length ? [] : [findings.why_none]), ...(findings.unanswered ?? []).map((row) => row.text)].filter(Boolean);
  const groups = new Map();
  for (const row of findings.others) {
    const title = row.official_map ?? (row.side ? `All maps, ${row.side}` : "All maps");
    groups.set(title, [...(groups.get(title) ?? []), row]);
  }
  return (
    <section className="stack" aria-labelledby="findings-heading">
      <h3 id="findings-heading">{findings.highlights.length ? "What stands out" : "Findings"}</h3>
      {findings.highlights.length ? (
        <ul className="finding-list">{findings.highlights.map((row) => <Finding key={row.id} finding={row} rounds={findings.rounds} highlight />)}</ul>
      ) : <p className="muted">{whyNothing(findings)}</p>}
      {findings.others.length || more.length ? (
        <details className="claim">
          <summary><strong>{findings.highlights.length ? "Everything else" : "All findings"}</strong> <span className="muted">{findings.others.length} that {findings.others.length === 1 ? "does" : "do"} not stand out</span></summary>
          <div className="detail-body stack">
            {more.map((text) => <p key={text} className="muted">{text}</p>)}
            {[...groups].map(([title, list]) => <Group key={title} title={title} list={list} rounds={findings.rounds} />)}
          </div>
        </details>
      ) : null}
      {findings.highlights.length && findings.rule ? <details className="small-print"><summary>What “stands out” means</summary><p className="muted">{findings.rule}</p></details> : null}
    </section>
  );
}
