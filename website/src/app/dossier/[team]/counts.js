"use client";

import React from "react";
import { RoundRefs } from "./clip";
import { allFirstKills, countTables, countText, inRounds, mostlyUnknown, SIDES } from "./correction-state";
import { RoundLink } from "./round-link";

const SIDE_WORDS = { attack: "attack", defense: "defense" };

function Lists({ claim, only, withMap, team }) {
  const groups = only === "left_out" ? [["Not counted", claim.left_out]] : claim.kind === "rounds_won"
    ? [["Won", claim.rounds], ["Lost", claim.against]]
    : [[`First kill by ${claim.player ?? team}`, claim.rounds], [claim.player ? "First kill by somebody else" : "First kill by the other team", claim.against]];
  return groups.filter(([, rows]) => rows.length).map(([title, rows]) => (
    <section key={title}>
      <h4>{title}: {inRounds(rows.length)}</h4>
      <RoundRefs rows={rows} withMap={withMap} link={RoundLink} />
    </section>
  ));
}

function CountRow({ title, cells, open, setOpen, panelId, withMap, team, note }) {
  const shown = cells.find((cell) => cell && open?.id === cell.id);
  return (
    <>
      <tr>
        <th scope="row">{title}</th>
        {cells.map((cell, index) => (
          <td key={SIDES[index]}>
            {cell ? <CountCell cell={cell} open={open} setOpen={setOpen} panelId={panelId} title={title} side={SIDES[index]} /> : <span className="muted">{note?.(SIDES[index]) ?? "Not read"}</span>}
          </td>
        ))}
      </tr>
      {shown ? (
        <tr className="count-panel">
          <td colSpan={3} id={panelId}>
            <div className="stack">
              <p>{shown.claim.text}</p>
              <Lists claim={shown.claim} only={open.only} withMap={withMap} team={team} />
            </div>
          </td>
        </tr>
      ) : null}
    </>
  );
}

function CountCell({ cell, open, setOpen, panelId, title, side }) {
  const { claim, id, text, leftOut } = cell;
  const button = (only, words, extra) => {
    const isOpen = open?.id === id && open.only === only;
    return (
      <button type="button" className={only === "count" ? "count-button" : "count-button left-out-button"} aria-expanded={isOpen} aria-controls={isOpen ? panelId : undefined}
        onClick={() => setOpen(isOpen ? null : { id, only })}>
        {words}<span className="sr-only">{extra}</span>
      </button>
    );
  };
  const about = `, ${title.toLowerCase()} on ${SIDE_WORDS[side]}`;
  return (
    <div className="count-cell">
      {claim.out_of ? button("count", text, about) : <span className="muted">{text}</span>}
      {leftOut && claim.left_out.length ? button("left_out", `${claim.left_out.length} not counted`, about) : null}
      {leftOut && mostlyUnknown(claim) ? <span className="count-warning">Most rounds are unknown</span> : null}
    </div>
  );
}

/** Rounds won and first kills for one map, or for all of them, by side. */
function CountTable({ table, team }) {
  const [open, setOpen] = React.useState(null);
  const panelId = React.useId();
  const row = (kind, claims, options) => SIDES.map((side) => (claims[side] ? { claim: claims[side], id: `${kind}:${side}`, ...options(claims[side]) } : null));
  const shared = { open, setOpen, panelId, team, withMap: table.map === null || table.games.size > 1 };
  return (
    <table className="count-table">
      <caption className="sr-only">Rounds won and first kills {table.map === null ? "on all maps" : `on ${table.map}`}</caption>
      <thead><tr><td /><th scope="col">Attack</th><th scope="col">Defense</th></tr></thead>
      <tbody>
        <CountRow title="Rounds won" cells={row("won", table.won, (claim) => ({ text: countText(claim), leftOut: true }))} {...shared} />
      </tbody>
      <tbody>
        <CountRow title="First kills" cells={row("known", table.known, (claim) => ({ text: claim.out_of ? `Known in ${inRounds(claim.out_of)}` : "Unknown", leftOut: true, claim: allKnown(table, claim.side) }))} {...shared} />
        {table.players.map((player) => (
          <CountRow key={player.player} title={player.player} cells={row(`player:${player.player}`, player, (claim) => ({ text: countText(claim), leftOut: false }))} {...shared}
            note={(side) => (table.known[side]?.out_of ? (table.known[side].left_out.length ? "None known" : "None") : table.known[side] ? "Unknown" : "Not read")} />
        ))}
      </tbody>
    </table>
  );
}

// The cell above the players stands for every known round, whoever had the first kill in it.
function allKnown(table, side) {
  const claim = allFirstKills(table, side);
  if (!claim.out_of) return claim;
  const missing = claim.left_out.length;
  return { ...claim, text: `The first kill is known in ${inRounds(claim.out_of)} on ${side}.${missing ? ` ${missing} ${missing === 1 ? "round is" : "rounds are"} not counted.` : ""}` };
}

export function Counts({ claims, team, headingRef }) {
  const headingId = React.useId();
  const tables = countTables(claims);
  if (!tables.length) return null;
  const [first, ...others] = tables;
  return (
    <section className="stack" aria-labelledby={headingId}>
      <div>
        <h3 id={headingId} ref={headingRef} tabIndex={-1}>What {team} did, {first.map === null ? "all maps" : first.map}</h3>
        <p className="muted">Tap a count to see its rounds and clips.</p>
      </div>
      <CountTable table={first} team={team} />
      {others.map((table) => (
        <details key={table.map} className="claim">
          <summary><strong>{table.map}</strong></summary>
          <div className="detail-body"><CountTable table={table} team={team} /></div>
        </details>
      ))}
    </section>
  );
}
