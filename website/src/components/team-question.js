"use client";

import React from "react";

/** Which of the two teams on the scoreboard is the scouted one. An answer can be changed later. */
export function TeamQuestion({ batchId, source, question, onChosen }) {
  const [sending, setSending] = React.useState("");
  const [error, setError] = React.useState("");

  async function choose(team) {
    if (sending) return;
    setError("");
    setSending(team);
    try {
      const response = await fetch(`/api/workflow/batches/${encodeURIComponent(batchId)}/scouted-team`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: source.index, names: question.names, team }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "The team was not saved. Try again.");
      onChosen(payload);
    } catch (caught) {
      setError(caught.message);
      setSending("");
    }
  }

  return (
    <fieldset className="match-choice">
      <legend>Which team do you want to scout?</legend>
      <p className="muted">{question.chosen
        ? `You chose ${question.chosen}. Choose the other one if that was wrong, and the rounds are read again for it.`
        : "The scoreboard shows these names. The rounds are saved when you choose one."}</p>
      <div className="status-line">
        {question.names.filter((team) => team !== question.chosen).map((team) => (
          <button key={team} type="button" className="secondary-button" aria-disabled={Boolean(sending)} onClick={() => choose(team)}>
            {sending === team ? "Starting…" : team}
          </button>
        ))}
      </div>
      {error ? <div role="alert" className="alert" data-tone="error">{error}</div> : null}
    </fieldset>
  );
}
