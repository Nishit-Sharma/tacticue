"use client";

import React from "react";
import { RoundRefs } from "./clip";
import { countTables, countText, mostlyUnknown, SIDES } from "./correction-state";
import { RoundLink } from "./round-link";

const SIDE_WORDS = { attack: "attack", defense: "defense" };

function Lists({ claim, only, withMap }) {
  const groups = only === "left_out" ? [["Left out", claim.left_out]] : claim.kind === "rounds_won"
    ? [["Won", claim.rounds], ["Lost", claim.against]]
    : [[claim.player ? `First kill by ${claim.player}` : null, claim.rounds], [claim.player ? "First kill by somebody else" : "First kill by the other team", claim.against]];
  return groups.filter(([, rows]) => rows.length).map(([title, rows]) => (
    <section key={title}>
      <h5>{title}: {rows.length} {rows.length === 1 ? "round" : "rounds"}</h5>
      <RoundRefs rows={rows} withMap={withMap} link={RoundLink} />
    </section>
  ));
}

function CountRow({ title, cells, open, setOpen, panelId, withMap, note }) {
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
              <Lists claim={shown.claim} only={open.only} withMap={withMap} />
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
      {leftOut && claim.left_out.length ? button("left_out", `${claim.left_out.length} left out`, about) : null}
      {leftOut && mostlyUnknown(claim) ? <span className="count-warning">Most rounds are unknown</span> : null}
    </div>
  );
}

/** Rounds won and first kills for one map, or for all of them, by side. */
function CountTable({ table }) {
  const [open, setOpen] = React.useState(null);
  const panelId = React.useId();
  const row = (kind, claims, options) => SIDES.map((side) => (claims[side] ? { claim: claims[side], id: `${kind}:${side}`, ...options(claims[side]) } : null));
  const shared = { open, setOpen, panelId, withMap: table.map === null };
  return (
    <table className="count-table">
      <caption className="sr-only">Rounds won and first kills {table.map === null ? "on all maps" : `on ${table.map}`}</caption>
      <thead><tr><td /><th scope="col">Attack</th><th scope="col">Defense</th></tr></thead>
      <tbody>
        <CountRow title="Rounds won" cells={row("won", table.won, (claim) => ({ text: countText(claim), leftOut: true }))} {...shared} />
      </tbody>
      <tbody>
        <CountRow title="First kills" cells={row("known", table.known, (claim) => ({ text: claim.out_of ? `${claim.out_of} known` : "Unknown", leftOut: true, claim: { ...claim, ...(claim.player === null ? {} : allKnown(claim)) } }))} {...shared} />
        {table.players.map((player) => (
          <CountRow key={player.player} title={player.player} cells={row(`player:${player.player}`, player, (claim) => ({ text: countText(claim), leftOut: false }))} {...shared}
            note={(side) => (table.known[side]?.out_of ? "None" : table.known[side] ? "Unknown" : "Not read")} />
        ))}
      </tbody>
    </table>
  );
}

// The cell above the players stands for every known round, whoever had the first kill in it.
function allKnown(claim) {
  return {
    player: null, all: true,
    text: `The first kill is known in ${claim.out_of} ${claim.out_of === 1 ? "round" : "rounds"} on ${claim.side}.${claim.left_out.length ? ` ${claim.left_out.length} ${claim.left_out.length === 1 ? "round is" : "rounds are"} left out.` : ""}`,
  };
}

export function Counts({ claims, team, headingRef }) {
  const tables = countTables(claims);
  if (!tables.length) return null;
  const [first, ...others] = tables;
  return (
    <section className="stack" aria-labelledby="counts-heading">
      <div>
        <h3 id="counts-heading" ref={headingRef} tabIndex={-1}>What {team} did, {first.map === null ? "all maps" : first.map}</h3>
        <p className="muted">Tap a count to see its rounds and clips.</p>
      </div>
      <CountTable table={first} />
      {others.map((table) => (
        <details key={table.map} className="claim">
          <summary><strong>{table.map}</strong></summary>
          <div className="detail-body"><CountTable table={table} /></div>
        </details>
      ))}
    </section>
  );
}
