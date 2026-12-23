"use client";

import React from "react";
import { followRoundLink, isPlainClick } from "./page-state";

export function roundKey(row) {
  return JSON.stringify([String(row?.map_game_id), row?.round_number]);
}

export function roundAnchorId(row) {
  return `round-${Array.from(roundKey(row), (char) => char.codePointAt(0).toString(16)).join("-")}`;
}

export function openRoundCard(id) {
  const card = document.getElementById(id);
  if (!(card instanceof HTMLDetailsElement)) return false;
  card.open = true;
  card.querySelector("summary")?.focus();
  return true;
}

export function RoundLink({ row, children }) {
  const id = roundAnchorId(row);
  const linkId = React.useId();
  return (
    <a
      id={linkId}
      href={`#${id}`}
      onClick={(event) => {
        if (!isPlainClick(event) || !document.getElementById(id)) return;
        event.preventDefault();
        followRoundLink(window, linkId, id, openRoundCard);
      }}
    >
      {children}
    </a>
  );
}
