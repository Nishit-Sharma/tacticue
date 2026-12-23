"""What a team does, found by counting rounds and kills.

Plain rounds and kills go in, findings come out. Nothing here reads a database, a file or a page.

When a finding stands out: the Target Team must differ both from its own other rounds and from the
opponent by more than luck would give. The limit is one report in twenty, shared over all the
findings of the report that have enough rounds to be compared.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from math import comb, sqrt
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .aggregate import Claim, RoundContext, RoundRef, Scope, _confidence

TARGET, OPPONENT = "target_team", "opponent"
SIDES = ("attack", "defense")
ANSWER_MS = 5_000  # The same time as a trade in the killfeed reader.
TEAM_SIZE = 5
ROUNDS_PER_HALF = 12
REGULAR_ROUNDS = 2 * ROUNDS_PER_HALF
MAX_HIGHLIGHTS = 5
LUCK_LIMIT = 0.05
SMALL_SAMPLE = 10  # Fewer cases than this are never highlighted, and nothing is compared with fewer.

RULE = (
    "A finding stands out when the team differs from its own other rounds and from the opponent by more than luck "
    "would give. The limit is strict enough that a team with no habits gets a highlight in at most 1 of 20 reports."
)

DISAGREES_WITH_RECORD = "the round differs from the official record and nobody reviewed it"
NO_WINNER = "the winner is not known"
NO_SIDE = "the side is not known"
NOT_COMPLETE = "a kill that matters here may be missing"
UNSURE_KILL = "a kill that matters here has no name or is not certain"
OTHER_DEATH = "the first death was not a kill by the other team"
NO_START = "the start of live play is not known"
NO_END = "the moment the round was decided is not known"
CAME_BACK = "a player died twice, so the number of players left is not certain"
MOSTLY_LEFT_OUT = "More than half of the rounds that could count were left out"
TOO_FEW = f"There are fewer than {SMALL_SAMPLE} cases to compare it with"
CUT_SHORT = "the round was over before 5 seconds had passed"


@dataclass(frozen=True)
class HabitKill:
    """One death. `certain` is False while somebody still has to check it."""

    id: str
    time_ms: int
    killer: Optional[str]
    victim: Optional[str]
    killer_role: Optional[str]
    victim_role: Optional[str]
    certain: bool = True
    cause: str = "kill"
    evidence_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or self.time_ms < 0:
            raise ValueError("a kill needs an id and a time that is not negative")
        if {self.killer_role, self.victim_role} - {TARGET, OPPONENT, None}:
            raise ValueError("a kill's roles are target_team, opponent or None")
        if self.cause not in {"kill", "spike", "other"}:
            raise ValueError("a kill's cause is kill, spike or other")

    @property
    def by_enemy(self) -> bool:
        return self.cause == "kill" and self.killer_role != self.victim_role

    @property
    def sure(self) -> bool:
        """Whether it is known who died and, for a kill, who did it."""

        victim = bool(_key(self.victim)) and self.victim_role is not None
        killer = self.cause != "kill" or (bool(_key(self.killer)) and self.killer_role is not None)
        return self.certain and victim and killer


@dataclass(frozen=True)
class HabitRound:
    """One Round, read by the app or reviewed.

    Every kill before `kills_known_until_ms` is in `kills`. None says that no kill of the round is missing; the
    default says that nothing is known.
    """

    context: RoundContext
    kills: Tuple[HabitKill, ...] = ()
    kills_known_until_ms: Optional[int] = 0
    live_start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    reviewed: bool = False
    official: str = "not_compared"  # or "agrees" or "disagrees" with the official record

    def __post_init__(self) -> None:
        if self.official not in {"agrees", "disagrees", "not_compared"}:
            raise ValueError("a round agrees, disagrees or is not compared with the official record")
        if len({kill.id for kill in self.kills}) != len(self.kills):
            raise ValueError("kill ids must be unique within a round")
        object.__setattr__(self, "kills", tuple(sorted(self.kills, key=lambda kill: kill.time_ms)))

    def knows(self, time_ms: int) -> bool:
        """Whether every kill up to and including this moment is known."""

        return self.kills_known_until_ms is None or time_ms < self.kills_known_until_ms


@dataclass(frozen=True)
class Finding:
    id: str
    kind: str
    topic: str
    scope: Scope
    sentence: str
    comparison: str
    count: int
    total: int
    unit: str
    rounds: Tuple[RoundRef, ...]
    other_rounds: Tuple[RoundRef, ...]
    maps: int
    elsewhere: Optional[Tuple[int, int]]
    opponent: Optional[Tuple[int, int]]
    left_out: Tuple[Tuple[str, int], ...]
    reviewed: int  # Rounds a person reviewed, of the rounds counted here.
    agrees: int  # Rounds that agree with the official record.
    not_reviewed: int
    behavior: bool
    chance: Optional[float] = None
    stands_out: Optional[str] = None  # "often" or "seldom"
    sureness: str = ""
    tell: Optional[str] = None
    # The fewest rounds a person has to confirm before a Candidate Tell is a Confirmed Tell.
    to_confirm: Tuple[RoundRef, ...] = ()
    # What is left without the rounds nobody reviewed: "holds", "fades" (no longer stands out), "flips" or "nothing".
    # None when every round was reviewed.
    reviewed_only: Optional[str] = None
    checked: str = ""  # The four fields above in words.
    suggestion: Optional[str] = None
    observation_ids: Tuple[str, ...] = ()
    other_observation_ids: Tuple[str, ...] = ()
    evidence_ids: Tuple[str, ...] = ()
    other_evidence_ids: Tuple[str, ...] = ()

    @property
    def pattern_rounds(self) -> Tuple[RoundRef, ...]:
        """The rounds that show the pattern: for something the team seldom does, those without it."""

        return self.other_rounds if self.stands_out == "seldom" else self.rounds

    def claim(self, meta_window_id: str) -> Optional[Claim]:
        """The same finding as an Inference of the report, or None when a Claim may not say it."""

        seldom = self.stands_out == "seldom"
        numerator = self.total - self.count if seldom else self.count
        ours, theirs = (self.observation_ids, self.evidence_ids), (self.other_observation_ids, self.other_evidence_ids)
        (observations, evidence), (against, against_evidence) = (theirs, ours) if seldom else (ours, theirs)
        if self.not_reviewed or not numerator or not observations or not evidence:
            return None
        support, contradiction = self.pattern_rounds, self.rounds if seldom else self.other_rounds
        return Claim(
            id=f"habit:{self.id}:{meta_window_id}",
            claim_type="tell" if self.tell else "tendency",
            label=self.sentence,
            meta_window_id=meta_window_id,
            scope=self.scope,
            numerator=numerator,
            denominator=self.total,
            confidence=_confidence(
                numerator=numerator,
                denominator=self.total,
                observations=len(support),
                independent_map_games=len({row.map_game_id for row in support}),
                contradictory_rounds=min(len(contradiction), self.total),
                recency_weight=1.0,
            ),
            supporting_observation_ids=observations,
            evidence_ids=evidence,
            supporting_rounds=support,
            contradictory_observation_ids=against,
            contradictory_evidence_ids=against_evidence,
            contradictory_rounds=contradiction,
            unknowns=tuple(f"left out {count} Rounds: {reason}" for reason, count in self.left_out),
            details={"sureness": self.sureness, "direction": self.stands_out},
            status=self.tell or "inference",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "scope": self.scope.to_dict(),
            "sentence": self.sentence,
            "comparison": self.comparison,
            "count": self.count,
            "total": self.total,
            "unit": self.unit,
            "rounds": [row.to_dict() for row in self.rounds],
            "other_rounds": [row.to_dict() for row in self.other_rounds],
            "maps": self.maps,
            "elsewhere": list(self.elsewhere) if self.elsewhere else None,
            "opponent": list(self.opponent) if self.opponent else None,
            "left_out": [{"reason": reason, "rounds": count} for reason, count in self.left_out],
            "reviewed": self.reviewed,
            "agrees_with_official_record": self.agrees,
            "not_reviewed": self.not_reviewed,
            "reviewed_only": self.reviewed_only,
            "checked": self.checked,
            "stands_out": self.stands_out,
            "sureness": self.sureness,
            "tell": self.tell,
            "to_confirm": [row.to_dict() for row in self.to_confirm],
            "suggestion": self.suggestion,
        }


@dataclass(frozen=True)
class HabitReport:
    team: str
    highlights: Tuple[Finding, ...]
    findings: Tuple[Finding, ...]  # The rest, in reading order.
    rounds: int
    maps: int
    compared: int  # Findings with enough rounds to be compared.
    left_out: Tuple[Tuple[str, int], ...]
    rule: str = RULE

    def to_dict(self) -> dict[str, object]:
        return {
            "team": self.team,
            "highlights": [row.to_dict() for row in self.highlights],
            "findings": [row.to_dict() for row in self.findings],
            "rounds": self.rounds,
            "maps": self.maps,
            "compared": self.compared,
            "left_out": [{"reason": reason, "rounds": count} for reason, count in self.left_out],
            "rule": self.rule,
        }


# One team's view of one round -------------------------------------------------------------------

# True or False counts. None: the question does not come up in this round. A text: left out, and why.
Answer = Union[bool, None, str]


class _View:
    def __init__(self, row: HabitRound, us: str, cuts: Optional[Tuple[int, int]]) -> None:
        self.row, self.us, self.cuts = row, us, cuts
        self.number = row.context.round_number
        self.ref = row.context.ref
        won, side = row.context.won, row.context.side
        self.side = side if side in SIDES else None
        if us == OPPONENT:
            won = None if won is None else not won
            self.side = {"attack": "defense", "defense": "attack", None: None}[self.side]
        self.won: Union[bool, str] = NO_WINNER if won is None else won
        self.asked: dict[object, Answer] = {}  # Every scope asks the same again.

    @cached_property
    def opening(self) -> Union[HabitKill, None, str]:
        """The first kill, None in a round without deaths, or why it is not known."""

        if not self.row.kills:
            return self.never
        first = self.row.kills[0]
        if not self.row.knows(first.time_ms):
            return NOT_COMPLETE
        # Two deaths in the same moment have no first one, unless the same team got both.
        level = [kill for kill in self.row.kills if kill.time_ms == first.time_ms]
        if any(not kill.certain or kill.victim_role is None for kill in level):
            return UNSURE_KILL
        if any(kill.cause == "kill" and kill.killer_role is None for kill in level):
            return UNSURE_KILL
        if not all(kill.by_enemy for kill in level):
            return OTHER_DEATH
        return first if len({kill.killer_role for kill in level}) == 1 else UNSURE_KILL

    @cached_property
    def deaths(self) -> Union[Tuple[Tuple[Optional[HabitKill], Union[HabitKill, None, str]], ...], str]:
        """Each death of this team that could be answered, with its answer, None, or why that is not known.

        The last row has no death when some of the round's last deaths may be missing.
        """

        if self.row.end_ms is None:
            return NO_END
        rows: list[Tuple[Optional[HabitKill], Union[HabitKill, None, str]]] = []
        kills = self.row.kills
        for index, death in enumerate(kills):
            if death.time_ms > self.row.end_ms or not self.row.knows(min(death.time_ms + ANSWER_MS, self.row.end_ms)):
                break
            near = [kill for kill in kills if kill.time_ms <= death.time_ms + ANSWER_MS]
            if death.victim_role is None or not death.certain or any(not kill.sure for kill in near):
                if death.victim_role != _other(self.us):
                    rows.append((death, UNSURE_KILL))
                continue
            if death.victim_role != self.us or not death.by_enemy:
                continue
            before = kills[:index]
            killer_dead = any(_key(kill.victim) == _key(death.killer) and kill.victim_role == death.killer_role
                              for kill in before)
            fallen = {_key(kill.victim) for kill in (*before, death) if kill.victim_role == self.us}
            if killer_dead or len(fallen) >= TEAM_SIZE:
                continue
            answer = next((kill for kill in near if kill.time_ms > death.time_ms
                           and _key(kill.victim) == _key(death.killer) and kill.victim_role == death.killer_role
                           and kill.killer_role == self.us and kill.cause == "kill"), None)
            beaten = {_key(kill.victim) for kill in kills
                      if kill.time_ms <= self.row.end_ms and kill.victim_role == _other(self.us)}
            # Decided by how the round ended and never by whether an answer came, or answers would look more common.
            if self.row.end_ms < death.time_ms + ANSWER_MS and len(beaten) < TEAM_SIZE:
                rows.append((death, CUT_SHORT))
            else:
                rows.append((death, answer))
        if not self.row.knows(self.row.end_ms):
            rows.append((None, NOT_COMPLETE))
        return tuple(rows)

    @property
    def all_deaths(self) -> Union[Tuple[Tuple[Optional[HabitKill], Union[HabitKill, None, str]], ...], str]:
        """The same, only when no death of the round can be missing."""

        return self.never if self.never and not isinstance(self.deaths, str) else self.deaths

    @cached_property
    def counts(self) -> Union[Tuple[Tuple[int, int], ...], str]:
        """Players left (ours, theirs) after each death until the round was decided, as far as the kills are known."""

        if self.row.end_ms is None:
            return NO_END
        kills = [kill for kill in self.row.kills if kill.time_ms <= self.row.end_ms and self.row.knows(kill.time_ms)]
        if any(not kill.certain or kill.victim_role is None or not _key(kill.victim) for kill in kills):
            return UNSURE_KILL
        victims = [(kill.victim_role, _key(kill.victim)) for kill in kills]
        lost = Counter(role for role, _ in victims)
        if len(set(victims)) != len(victims) or max(lost.values(), default=0) > TEAM_SIZE:
            return CAME_BACK
        left, states = {self.us: TEAM_SIZE, _other(self.us): TEAM_SIZE}, []
        for index, (role, _) in enumerate(victims):
            left[role] -= 1
            # Deaths in the same moment count as one step.
            if index + 1 == len(kills) or kills[index + 1].time_ms != kills[index].time_ms:
                states.append((left[self.us], left[_other(self.us)]))
        return tuple(states)

    @property
    def never(self) -> Optional[str]:
        """The answer when nothing fits: it did not happen, or it may have happened unseen."""

        until, end = self.row.kills_known_until_ms, self.row.end_ms
        return None if until is None or (end is not None and self.row.knows(end)) else NOT_COMPLETE


def _won(view: _View) -> Answer:
    return view.won


def _first_of_half(view: _View) -> Answer:
    return view.won if view.number in (1, ROUNDS_PER_HALF + 1) else None


def _after_first_of_half(view: _View) -> Answer:
    return view.won if view.number in (2, 3, ROUNDS_PER_HALF + 2, ROUNDS_PER_HALF + 3) else None


def _first_kill(view: _View) -> Answer:
    first = view.opening
    return first.killer_role == view.us if isinstance(first, HabitKill) else first


def _won_when(happened: Callable[[_View], Answer], wanted: bool) -> Callable[[_View], Answer]:
    def answer(view: _View) -> Answer:
        value = happened(view)
        if value is None or isinstance(value, str):
            return value
        return view.won if value == wanted else None

    return answer


def _first_death_answered(view: _View) -> Answer:
    deaths = view.deaths
    if isinstance(deaths, str):
        return deaths
    if not deaths:
        return None
    answer = deaths[0][1]
    return answer if isinstance(answer, str) else answer is not None


def _opening_time(view: _View) -> Union[int, None, str]:
    first = view.opening
    if not isinstance(first, HabitKill):
        return first
    start = view.row.live_start_ms
    return NO_START if start is None or start > first.time_ms else first.time_ms - start


def _pace(early: bool) -> Callable[[_View], Answer]:
    def answer(view: _View) -> Answer:
        if view.side is None:
            return NO_SIDE
        if view.side != "attack":
            return None
        time = _opening_time(view)
        if time is None or isinstance(time, str) or view.cuts is None:
            return time if isinstance(time, str) else None
        return time <= view.cuts[0] if early else time > view.cuts[1]

    return answer


def _one_more(view: _View) -> Answer:
    """Whether we are the side with one player more, the first time that is so after both lost somebody."""

    if isinstance(view.counts, str):
        return view.counts
    for ours, theirs in view.counts:
        if max(ours, theirs) < TEAM_SIZE and min(ours, theirs) > 0 and abs(ours - theirs) == 1:
            return ours > theirs
    return view.never


def _last_player_first(view: _View) -> Answer:
    if isinstance(view.counts, str):
        return view.counts
    for ours, theirs in view.counts:
        if min(ours, theirs) == 1 and ours != theirs:
            return ours == 1
        if min(ours, theirs) <= 1:
            return None
    return view.never


@dataclass(frozen=True)
class _Kind:
    name: str
    topic: str  # One highlight per topic.
    answer: Callable[[_View], Answer]
    sentence: str
    behavior: bool = False
    # Every round answers it for both teams, and a yes of one is a no of the other.
    shared: bool = False
    paired: bool = False  # Both teams can answer it in one round, each for itself.
    compared: bool = True
    mirrors: bool = False  # Over all rounds the opponent's number of another finding says the same.
    sides: Tuple[Optional[str], ...] = (None, *SIDES)
    often: str = ""
    seldom: str = ""


# Each suggestion follows from its finding alone: the app knows no positions, abilities, money or plans.
_KINDS = (
    _Kind("rounds_won", "won", _won, "{team} won {n} of {of} {rounds}{where}.", shared=True,
          often="Consider giving these rounds the most time when you prepare.",
          seldom="Consider these the rounds where you can expect the most, and watch the ones they lost first."),
    _Kind("first_of_half", "half_start", _first_of_half, "{team} won {n} of {of} first rounds of a half{where}.",
          shared=True,
          often="Consider extra preparation for the first round of each half.",
          seldom="Consider the first round of each half a good chance, and watch how they lost these."),
    _Kind("after_first_of_half", "half_start", _after_first_of_half,
          "{team} won {n} of {of} second and third rounds of a half{where}.", shared=True, compared=False),
    _Kind("first_kill", "first_kill", _first_kill, "{team} got the first kill in {n} of {of} {rounds}{where}.",
          behavior=True, shared=True,
          often="Consider watching these rounds together to see how the first kill happens, and prepare for that fight.",
          seldom="Consider looking for the first fight in these rounds, since they usually lose it."),
    _Kind("won_after_first_kill", "after_first_kill", _won_when(_first_kill, True),
          "{team} won {n} of {of} {rounds}{where} in which it got the first kill.",
          often="Consider practising rounds that start with your first player lost, since they rarely let those go.",
          seldom="Remind your players that losing the first player to this team does not lose the round."),
    _Kind("won_after_first_death", "after_first_kill", _won_when(_first_kill, False),
          "{team} won {n} of {of} {rounds}{where} in which it lost the first player.", mirrors=True,
          often="Consider staying careful after your first kill, since they often still win the round.",
          seldom="Consider making the first kill your main aim in these rounds, since they seldom recover from it."),
    _Kind("first_kill_early", "pace", _pace(True),
          "The first kill came early (within {early}) in {n} of {of} rounds in which {team} attacked{where}.",
          behavior=True, sides=("attack",),
          often="Consider being ready for a fight from the first seconds when they attack.",
          seldom="Consider not expecting an early fight when they attack."),
    _Kind("first_kill_late", "pace", _pace(False),
          "The first kill came late (after {late}) in {n} of {of} rounds in which {team} attacked{where}.",
          behavior=True, sides=("attack",),
          often="Consider staying patient when they attack, since the first fight tends to come late.",
          seldom="Consider being ready before the late part of the round when they attack."),
    _Kind("first_death_answered", "answers", _first_death_answered,
          "{team} answered its first death within 5 seconds in {n} of {of} {rounds}{where}.",
          behavior=True, paired=True,
          often="After your first kill, expect the next fight within 5 seconds.",
          seldom="After your first kill, consider that a quick answer seldom comes, and use that time."),
    _Kind("won_with_one_more", "few_left", _won_when(_one_more, True),
          "{team} won {n} of {of} {rounds}{where} in which it had one player more after both teams had lost someone.",
          often="Consider practising these endings from one player down.",
          seldom="Remind your players that one player down is still open against this team."),
    _Kind("won_with_one_fewer", "few_left", _won_when(_one_more, False),
          "{team} won {n} of {of} {rounds}{where} in which it had one player fewer after both teams had lost someone.",
          mirrors=True,
          often="Consider practising how you finish rounds with one player more, since they often turn these.",
          seldom="Consider watching how they lose these rounds, since they seldom turn one."),
    _Kind("won_with_last_player", "last_player", _won_when(_last_player_first, True),
          "{team} won {n} of {of} {rounds}{where} in which it was the first team down to its last player.",
          often="Consider practising how you finish against one last player.",
          seldom="Keep it simple against their last player: they seldom win from there."),
)


# Luck -------------------------------------------------------------------------------------------

# Chance of a count this high, this low, and of the highest and lowest count these totals allow.
_Tails = Tuple[float, float, float, float]


@lru_cache(maxsize=65536)
def _same_rate(tables: Tuple[Tuple[int, int, int], ...], observed: int) -> _Tails:
    """Exact test of one rate against another within each group. A table is (our total, their total, yes of both)."""

    chances, lowest = [1.0], 0
    for ours, theirs, yes in tables:
        low, high = max(0, yes - theirs), min(ours, yes)
        every = comb(ours + theirs, yes)
        part = [comb(ours, count) * comb(theirs, yes - count) / every for count in range(low, high + 1)]
        joined = [0.0] * (len(chances) + len(part) - 1)
        for left, first in enumerate(chances):
            for right, second in enumerate(part):
                joined[left + right] += first * second
        chances, lowest = joined, lowest + low
    at = observed - lowest
    return min(1.0, sum(chances[at:])), min(1.0, sum(chances[: at + 1])), chances[-1], chances[0]


@lru_cache(maxsize=65536)
def _even(count: int, total: int, share: float = 0.5) -> _Tails:
    chances = [comb(total, hit) * share**hit * (1 - share) ** (total - hit) for hit in range(total + 1)]
    return min(1.0, sum(chances[count:])), min(1.0, sum(chances[: count + 1])), chances[-1], chances[0]


def _limit(smallest: Sequence[float]) -> Tuple[float, int]:
    """Share the limit over the findings that could reach it at all, and say how many those are (Tarone's rule)."""

    ordered = sorted(smallest)
    for shares in range(1, len(ordered) + 1):
        if sum(value <= LUCK_LIMIT / shares for value in ordered) <= shares:
            return LUCK_LIMIT / shares, sum(value <= LUCK_LIMIT / shares for value in ordered)
    return LUCK_LIMIT, 0


def _range_in_ten(count: int, total: int) -> str:
    """The rates that still fit this count (95 % Wilson interval), in rounds out of ten."""

    z, rate = 1.96, count / total
    middle = (rate + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    low, high = round(10 * (middle - spread)), round(10 * (middle + spread))
    return f"about {low} in 10" if low == high else f"{low} to {high} in 10"


# Counting ---------------------------------------------------------------------------------------


@dataclass
class _Count:
    yes: list[_View] = field(default_factory=list)
    no: list[_View] = field(default_factory=list)
    left_out: Counter[str] = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return len(self.yes) + len(self.no)

    @property
    def pair(self) -> Tuple[int, int]:
        return len(self.yes), self.total


def _count(views: Iterable[_View], answer: Callable[[_View], Answer]) -> _Count:
    result = _Count()
    for view in views:
        if answer not in view.asked:
            view.asked[answer] = answer(view)
        value = view.asked[answer]
        if isinstance(value, str):
            result.left_out[value] += 1
        elif value is not None:
            (result.yes if value else result.no).append(view)
    return result


def _against(ours: _Count, theirs: _Count, group: Callable[[_View], object]) -> Optional[_Tails]:
    """Compare two sets of rounds that share none, group by group."""

    groups: dict[object, list[int]] = {}
    for at, views in enumerate((ours.yes, ours.no, theirs.yes, theirs.no)):
        for view in views:
            groups.setdefault(group(view), [0, 0, 0, 0])[at] += 1
    both = [row for row in groups.values() if row[0] + row[1] and row[2] + row[3]]
    if not both:
        return None
    tables = tuple(sorted((yes + no, yes_2 + no_2, yes + yes_2) for yes, no, yes_2, no_2 in both))
    return _same_rate(tables, sum(row[0] for row in both))


def _paired(ours: _Count, theirs: _Count) -> Optional[_Tails]:
    """Compare both teams in the same rounds: only rounds where one did it and the other did not say anything."""

    other = {view.ref: True for view in theirs.yes} | {view.ref: False for view in theirs.no}
    more = sum(other.get(view.ref) is False for view in ours.yes)
    fewer = sum(other.get(view.ref) is True for view in ours.no)
    return _even(more, more + fewer) if more + fewer else None


@dataclass(frozen=True)
class _Tested:
    finding: Finding
    chance: float = 1.0
    smallest: float = 1.0
    direction: Optional[str] = None
    not_compared: str = ""  # Why a finding that is meant to be compared was not.

    def passes(self, limit: float) -> bool:
        return self.smallest <= limit and self.chance <= limit


def _too_thin(cases: Iterable[Tuple[int, int]]) -> str:
    """Why these cannot be compared, if so. Each is the number of cases and of rounds left out.

    Rounds whose kills are all known are not a fair pick of all rounds: a busy round is read whole less often.
    """

    cases = tuple(cases)
    if any(left_out > total for total, left_out in cases):
        return MOSTLY_LEFT_OUT
    return TOO_FEW if any(total < SMALL_SAMPLE for total, _ in cases) else ""


def _judge(finding: Finding, tests: Sequence[Optional[_Tails]]) -> _Tested:
    """All comparisons must point the same way, so the weakest one counts."""

    if not tests or any(test is None for test in tests):
        return _Tested(finding)
    high, low, most, least = (max(test[at] for test in tests if test) for at in range(4))
    return _Tested(finding, min(1.0, 2 * min(high, low)), min(1.0, 2 * min(most, least)),
                   "often" if high < low else "seldom")


# The report -------------------------------------------------------------------------------------


def find_habits(rounds: Iterable[HabitRound]) -> HabitReport:
    """Every finding about the Target Team of these Rounds, at most five of them highlighted.

    Machine-read Rounds count. A finding says how many of its Rounds a person reviewed, is a Candidate Tell at
    most until enough of them are, and is no Claim while one of them is not.
    """

    given = sorted(rounds, key=lambda row: row.context.ref)
    if not given:
        raise ValueError("habits need at least one Round")
    if len({row.context.ref for row in given}) != len(given):
        raise ValueError("a Round was given twice")
    if len({_key(row.context.target_team) for row in given}) != 1:
        raise ValueError("habits describe one Target Team")
    if len({row.context.meta_window_id for row in given}) != 1:
        raise ValueError("habits cannot mix Meta Windows")
    if any(len({row.context.official_map for row in given if row.context.map_game_id == game}) != 1
           for game in {row.context.map_game_id for row in given}):
        raise ValueError("a Map Game is played on one Official Map")
    used = [row for row in _with_known_sides(given) if row.reviewed or row.official != "disagrees"]
    left_out = ((DISAGREES_WITH_RECORD, len(given) - len(used)),) if len(used) < len(given) else ()
    team = given[0].context.target_team
    if not used:
        return HabitReport(team, (), (), 0, 0, 0, left_out)

    times = sorted(time for row in used if isinstance(time := _opening_time(_View(row, TARGET, None)), int))
    cuts = (times[(len(times) - 1) // 3], times[(2 * len(times) - 1) // 3]) if len(times) >= 3 else None
    names = {_key(row.context.opponent): row.context.opponent for row in used}
    words = _Words(team, next(iter(names.values())) if len(names) == 1 else "The opponents", cuts, used)
    tested, limit, compared = _all_findings(used, words)
    reviewed = [row for row in used if row.reviewed]
    alone, alone_limit, _ = _all_findings(reviewed, words) if 0 < len(reviewed) < len(used) else ([], 0.0, 0)
    without = {_question(row.finding): (row, row.passes(alone_limit)) for row in alone}

    passed = sorted((row for row in tested if row.passes(limit)), key=lambda row: (row.chance, row.finding.id))
    best: dict[str, _Tested] = {}
    for row in passed:
        best.setdefault(row.finding.topic, row)
    chosen = list(best.values())[:MAX_HIGHLIGHTS]
    seen = {row.context.ref: row for row in used}
    finished = {
        row.finding.id: _finish(row, row in passed, row in chosen, without.get(_question(row.finding)), seen)
        for row in tested
    }
    return HabitReport(
        team,
        tuple(finished[row.finding.id] for row in chosen),
        tuple(finished[row.finding.id] for row in tested if row not in chosen),
        len(used),
        len({row.context.map_game_id for row in used}),
        compared,
        left_out,
    )


def _all_findings(used: Sequence[HabitRound], words: _Words) -> tuple[list[_Tested], float, int]:
    ours = [_View(row, TARGET, words.cuts) for row in used]
    theirs = [_View(row, OPPONENT, words.cuts) for row in used]
    tested: list[_Tested] = []
    for scope in _scopes(used):
        for kind in _KINDS:
            row = _finding(kind, scope, ours, theirs, words)
            if row:
                tested.append(row)
        tested.extend(_death_findings(scope, ours, theirs, words))
        tested.extend(_player_findings(scope, ours, theirs, words))
    tested.extend(_second_half(ours, theirs, words))
    return tested, *_limit([row.smallest for row in tested])


def _question(finding: Finding) -> tuple[str, str]:
    """What a finding asks, whoever the answer names."""

    return finding.kind, replace(finding.scope, player=None).name


def _with_known_sides(rounds: Sequence[HabitRound]) -> list[HabitRound]:
    """A team keeps its side for a whole half. Where the rounds of a half disagree, none of them is believed."""

    sides: dict[tuple[str, int], set[str]] = {}
    for row in rounds:
        context = row.context
        if context.round_number <= REGULAR_ROUNDS and context.side in SIDES:
            sides.setdefault(_half(context), set()).add(context.side)
    return [replace(row, context=replace(row.context, side="unknown"))
            if len(sides.get(_half(row.context), ())) > 1 else row for row in rounds]


def _half(context: RoundContext) -> tuple[str, int]:
    return context.map_game_id, min((context.round_number - 1) // ROUNDS_PER_HALF, 2)


def _scopes(rounds: Sequence[HabitRound]) -> tuple[Scope, ...]:
    maps = sorted({row.context.official_map for row in rounds})
    return (
        Scope(),
        *(Scope(side=side) for side in SIDES),
        *(Scope(official_map=name, side=side) for name in maps for side in (None, *SIDES)),
    )


def _on_map(view: _View, scope: Scope) -> bool:
    return scope.official_map is None or view.row.context.official_map == scope.official_map


def _inside(view: _View, scope: Scope) -> bool:
    return _on_map(view, scope) and scope.side in (None, view.side)


def _finding(kind: _Kind, scope: Scope, ours: Sequence[_View], theirs: Sequence[_View],
             words: _Words) -> Optional[_Tested]:
    if scope.side not in kind.sides and not (kind.sides == ("attack",) and scope.side is None):
        return None
    if kind.sides == ("attack",) and scope.side is None:
        return None
    mine = _count((view for view in ours if _inside(view, scope)), kind.answer)
    if not mine.total:
        return None
    if scope.side:
        mine.left_out[NO_SIDE] += sum(view.side is None and _on_map(view, scope) for view in ours)
    other = _count((view for view in theirs if _inside(view, scope)), kind.answer)
    # A side is held against the other side, a map against the other maps.
    if scope.official_map:
        rest = [view for view in ours if not _on_map(view, scope) and scope.side in (None, view.side)]
    else:
        rest = [view for view in ours if scope.side and view.side == _other_side(scope.side)]
    elsewhere = _count(rest, kind.answer)
    finding = _make(
        kind.name, kind.topic, scope, mine, words, behavior=kind.behavior,
        sentence=words.fill(kind.sentence, mine.pair, scope),
        comparison=words.compare(mine.pair, elsewhere.pair, other.pair, scope),
        elsewhere=elsewhere.pair, opponent=other.pair,
    )
    if kind.name == "after_first_of_half":
        finding = replace(finding, comparison=" ".join(filter(None, (_after_the_first(mine, ours), finding.comparison))))
    # The rounds of one map hang together: who won the last one often wins the next. So one side of one map is never
    # held up as special, and a result, which is what such a streak changes most, needs two maps.
    one_story = finding.maps < 2 and (scope.side or not kind.behavior)
    if not kind.compared or one_story or (scope.official_map and scope.side) or (kind.mirrors and not scope.side):
        return _Tested(finding)
    # The first kill when the other team attacks is the opponent's pace, so there is no other side to hold it to.
    alone = scope == Scope() or (kind.sides == ("attack",) and not scope.official_map)
    held = (mine, other) if alone else (mine, other, elsewhere)
    if thin := _too_thin((row.total, row.left_out.total()) for row in held):
        return _Tested(finding, not_compared=thin)
    if scope.side:
        opponent = _against(mine, other, lambda view: view.ref.map_game_id)
        own = [] if alone else [_against(mine, elsewhere, lambda view: view.ref.map_game_id)]
        return _judge(finding, [*own, opponent])
    opponent = _paired(mine, other) if kind.shared or kind.paired else _against(mine, other, lambda view: view.side)
    own = [_against(mine, elsewhere, lambda view: view.side)] if scope.official_map else []
    return _judge(finding, [*own, opponent])


def _after_the_first(mine: _Count, ours: Sequence[_View]) -> str:
    first = {(view.ref.map_game_id, view.number): view.won for view in ours}
    parts = []
    for won, word in ((True, "won"), (False, "lost")):
        def follows(view: _View) -> bool:
            opening = 1 if view.number <= ROUNDS_PER_HALF else ROUNDS_PER_HALF + 1
            return first.get((view.ref.map_game_id, opening)) is won

        yes, no = sum(map(follows, mine.yes)), sum(map(follows, mine.no))
        if yes + no:
            parts.append(f"{yes} of {yes + no} after it {word} the first round")
    return _sentence(", ".join(parts))


def _second_half(ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """Second halves against first halves on the same side, so that a strong side is not taken for a change."""

    def late(view: _View) -> bool:
        return ROUNDS_PER_HALF < view.number <= REGULAR_ROUNDS

    mine = _count(filter(late, ours), _won)
    if not mine.total:
        return []
    before = _count((view for view in ours if view.number <= ROUNDS_PER_HALF), _won)
    other = _count(filter(late, theirs), _won)
    text = f"First halves: {before.pair[0]} of {before.pair[1]}." if before.total else ""
    own = _against(mine, before, lambda view: view.side)
    thin = _too_thin((row.total, row.left_out.total()) for row in (mine, before, other))
    finding = _make("second_half", "second_half", Scope(), mine, words, behavior=False,
                    sentence=words.fill("{team} won {n} of {of} rounds in second halves.", mine.pair, Scope()),
                    comparison=text, elsewhere=before.pair, opponent=other.pair)
    return [_Tested(finding, not_compared=thin) if thin else _judge(finding, [own, _paired(mine, other)])]


def _death_findings(scope: Scope, ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """All deaths, not only the first of a round. Several can come from one round, so luck is not worked out."""

    totals = []
    for views in (ours, theirs):
        answered, rows, left_out = 0, [], Counter()
        for view in (view for view in views if _inside(view, scope)):
            if isinstance(view.all_deaths, str):
                left_out[view.all_deaths] += 1
                continue
            known = [(view, death, answer) for death, answer in view.all_deaths if death and not isinstance(answer, str)]
            left_out.update({answer for _, answer in view.all_deaths if isinstance(answer, str)})
            answered += sum(answer is not None for _, _, answer in known)
            rows.extend(known)
        totals.append((answered, rows, left_out))
    (answered, rows, left_out), (other, other_rows, _) = totals
    if not rows:
        return []
    yes = [(view, (death, answer)) for view, death, answer in rows if answer is not None]
    no = [(view, (death,)) for view, death, answer in rows if answer is None]
    if scope.side:
        left_out[NO_SIDE] += sum(view.side is None and _on_map(view, scope) for view in ours)
    return [_Tested(_from_kills(
        "deaths_answered", "answers", scope, yes, no, left_out, words,
        sentence=words.fill("A teammate answered {n} of {of} deaths of {team} within 5 seconds{when}{where}.",
                            (answered, len(rows)), scope),
        comparison=_sentence(f"{words.opponent}: {other} of {len(other_rows)}") if other_rows else "",
        opponent=(other, len(other_rows)),
    ))]


_PLAYER_KINDS = (
    ("first_kill_by", "{team} got {n} of its {of} first kills{when}{where} from {player}.",
     "Consider making sure every player knows that {player} is the one who most often gets their first kill."),
    ("first_death_of", "In {n} of the {of} {rounds}{where} in which {team} lost the first player, that was {player}.",
     "Consider watching these rounds to see how {player} is caught first."),
    ("answers_by", "{team} got {n} of its {of} answers to a teammate's death{when}{where} from {player}.", ""),
    ("unanswered_death_of", "Of the {of} deaths of {team} that nobody answered{when}{where}, {n} were of {player}.", ""),
)


def _player_findings(scope: Scope, ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """The one player with the most, against an equal share of five and against the opponent's top player."""

    result = []
    for name, sentence, advice in _PLAYER_KINDS:
        kills, left_out = _named(name, (view for view in ours if _inside(view, scope)))
        other, other_left_out = _named(name, (view for view in theirs if _inside(view, scope)))
        if not kills:
            continue
        if scope.side:
            left_out[NO_SIDE] += sum(view.side is None and _on_map(view, scope) for view in ours)
        shares = Counter(_key(player) for _, _, player in kills)
        top = min(shares, key=lambda key: (-shares[key], key))
        count, total = shares[top], len(kills)
        shown = next(player for _, _, player in kills if _key(player) == top)
        others = Counter(_key(player) for _, _, player in other)
        most = max(others.values(), default=0)
        finding = _from_kills(
            name, name, replace(scope, player=shown),
            [(view, (kill,)) for view, kill, player in kills if _key(player) == top],
            [(view, (kill,)) for view, kill, player in kills if _key(player) != top], left_out, words,
            sentence=words.fill(sentence, (count, total), scope, player=shown),
            comparison=_sentence(f"The top player of {words.opponent_inside}: {most} of {len(other)}") if other else "",
            opponent=(most, len(other)), behavior=True, suggestion=advice.replace("{player}", shown),
        )
        # The answers of one round can hang together, so only what happens once per round is compared.
        if scope != Scope() or not advice:
            result.append(_Tested(finding))
            continue
        if thin := _too_thin(((total, left_out.total()), (len(other), other_left_out.total()))):
            result.append(_Tested(finding, not_compared=thin))
            continue
        # Every team has somebody who opens more fights than the others. So an equal share is not enough to hold it to.
        high, _, highest, _ = _even(count, total, 1 / TEAM_SIZE)
        above, _, most_above, _ = _same_rate(((total, len(other), count + most),), count)
        tie = list(shares.values()).count(count) > 1
        # Five players could have been the top one.
        result.append(_Tested(finding, 1.0 if tie else min(1.0, max(TEAM_SIZE * high, above)),
                              min(1.0, max(TEAM_SIZE * highest, most_above)), "often"))
    return result


def _named(name: str, views: Iterable[_View]) -> tuple[list[tuple[_View, HabitKill, str]], Counter[str]]:
    rows: list[tuple[_View, HabitKill, str]] = []
    left_out: Counter[str] = Counter()
    for view in views:
        if name in ("first_kill_by", "first_death_of"):
            first = view.opening
            if isinstance(first, str):
                left_out[first] += 1
            elif first and (first.killer_role == view.us) == (name == "first_kill_by"):
                level = {_key(kill.killer if name == "first_kill_by" else kill.victim)
                         for kill in view.row.kills if kill.time_ms == first.time_ms}
                player = first.killer if name == "first_kill_by" else first.victim
                if len(level) == 1 and player and _key(player):
                    rows.append((view, first, player))
                else:
                    left_out[UNSURE_KILL] += 1
            continue
        if isinstance(view.all_deaths, str):
            left_out[view.all_deaths] += 1
            continue
        left_out.update({answer for _, answer in view.all_deaths if isinstance(answer, str)})
        for death, answer in view.all_deaths:
            if isinstance(answer, HabitKill) and name == "answers_by":
                rows.append((view, answer, answer.killer or ""))
            elif death and answer is None and name == "unanswered_death_of":
                rows.append((view, death, death.victim or ""))
    return rows, left_out


# Findings in words ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Words:
    team: str
    opponent: str
    cuts: Optional[Tuple[int, int]]
    used: Sequence[HabitRound]

    @property
    def opponent_inside(self) -> str:
        return "the opponents" if self.opponent == "The opponents" else self.opponent

    def fill(self, sentence: str, pair: Tuple[int, int], scope: Scope, player: str = "") -> str:
        games = {row.context.map_game_id for row in self.used if row.context.official_map == scope.official_map}
        where = f" on {scope.official_map}" if scope.official_map else ""
        where += f" ({len(games)} maps)" if len(games) > 1 else ""
        rounds = f"{scope.side} rounds" if scope.side else "rounds"
        early, late = (f"{cut / 1000:.0f} seconds" for cut in self.cuts or (0, 0))
        return sentence.format(team=self.team, player=player, n=pair[0], of=pair[1], rounds=rounds, where=where,
                               when=f" in {rounds}" if scope.side else "", early=early, late=late)

    def compare(self, mine: Tuple[int, int], elsewhere: Tuple[int, int], other: Tuple[int, int], scope: Scope) -> str:
        parts = []
        if elsewhere[1]:
            name = "Other maps" if scope.official_map else f"On {_other_side(scope.side or '')}"
            parts.append(f"{name}: {elsewhere[0]} of {elsewhere[1]}")
        # Over the same rounds the opponent's wins are just the rest of ours.
        if other[1] and other != (mine[1] - mine[0], mine[1]):
            side = f" on {scope.side}" if scope.side else ""
            parts.append(f"{self.opponent}{side}: {other[0]} of {other[1]}")
        return " ".join(map(_sentence, parts))


def _make(name: str, topic: str, scope: Scope, count: _Count, words: _Words, *, behavior: bool, sentence: str,
          comparison: str, elsewhere: Optional[Tuple[int, int]], opponent: Optional[Tuple[int, int]]) -> Finding:
    def seen(views: Sequence[_View]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """A result rests on the round itself, a behaviour on its kills."""

        ids, evidence = [], []
        for view in views:
            kills = [kill for kill in view.row.kills if kill.evidence_ids] if behavior else []
            ids.extend(kill.id for kill in kills)
            evidence.extend(item for kill in kills for item in kill.evidence_ids)
            if not behavior and view.row.context.evidence_ids:
                ids.append(f"outcome:{view.ref.map_game_id}:{view.ref.round_number}")
                evidence.extend(view.row.context.evidence_ids)
        return tuple(dict.fromkeys(ids)), tuple(dict.fromkeys(evidence))

    everything = [*count.yes, *count.no]
    (ids, evidence), (other_ids, other_evidence) = seen(count.yes), seen(count.no)
    return Finding(
        id=f"{name}:{scope.name}", kind=name, topic=topic, scope=scope, sentence=sentence, comparison=comparison,
        count=len(count.yes), total=count.total, unit="rounds",
        rounds=tuple(sorted(view.ref for view in count.yes)), other_rounds=tuple(sorted(view.ref for view in count.no)),
        maps=len({view.ref.map_game_id for view in everything}),
        elsewhere=elsewhere if elsewhere and elsewhere[1] else None, opponent=opponent if opponent and opponent[1] else None,
        left_out=_reasons(count.left_out), **_checks(everything),
        behavior=behavior, observation_ids=ids, other_observation_ids=other_ids,
        evidence_ids=evidence, other_evidence_ids=other_evidence,
    )


_KillRows = Sequence[Tuple[_View, Tuple[HabitKill, ...]]]


def _from_kills(name: str, topic: str, scope: Scope, yes: _KillRows, no: _KillRows, left_out: Counter[str],
                words: _Words, *, sentence: str, comparison: str, opponent: Tuple[int, int], behavior: bool = True,
                suggestion: str = "") -> Finding:
    def ids(rows: _KillRows) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(kill.id for _, kills in rows for kill in kills))

    def evidence(rows: _KillRows) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(item for _, kills in rows for kill in kills for item in kill.evidence_ids))

    views = {view.ref: view for view, _ in (*yes, *no)}
    return Finding(
        id=f"{name}:{scope.name}", kind=name, topic=topic, scope=scope, sentence=sentence, comparison=comparison,
        count=len(yes), total=len(yes) + len(no), unit="rounds" if name.startswith("first_") else "deaths",
        rounds=tuple(sorted({view.ref for view, _ in yes})), other_rounds=tuple(sorted({view.ref for view, _ in no})),
        maps=len({ref.map_game_id for ref in views}), elsewhere=None, opponent=opponent if opponent[1] else None,
        left_out=_reasons(left_out), **_checks(views.values()),
        behavior=behavior, suggestion=suggestion or None, observation_ids=ids(yes), other_observation_ids=ids(no),
        evidence_ids=evidence(yes), other_evidence_ids=evidence(no),
    )


def _checks(views: Iterable[_View]) -> dict[str, int]:
    rows = [view.row for view in views]
    reviewed = sum(row.reviewed for row in rows)
    return {"reviewed": reviewed, "not_reviewed": len(rows) - reviewed,
            "agrees": sum(row.official == "agrees" for row in rows)}


def _lean(finding: Finding) -> int:
    """1 when the team does it more often than the numbers beside it, -1 when less often, 0 when they disagree."""

    signs = set()
    for other in filter(None, (finding.elsewhere, finding.opponent)):
        gap = finding.count * other[1] - other[0] * finding.total
        signs.add((gap > 0) - (gap < 0))
    signs.discard(0)
    return signs.pop() if len(signs) == 1 else 0


def _reviewed_only(finding: Finding, stands_out: Optional[str], without: Optional[Tuple[_Tested, bool]]) -> Optional[str]:
    if not finding.not_reviewed:
        return None
    if without is None:
        return "nothing"
    row, still = without
    # Another player with the most is another answer.
    if row.finding.scope != finding.scope or _lean(row.finding) * _lean(finding) < 0:
        return "flips"
    if stands_out:
        return "holds" if still else "fades"
    return "holds"


def _to_confirm(shown: Sequence[RoundRef], seen: Mapping[RoundRef, HabitRound]) -> Tuple[RoundRef, ...]:
    """The fewest rounds that, once confirmed, give three confirmed Rounds on two Map Games."""

    confirmed = [ref for ref in shown if seen[ref].reviewed]
    # Rounds that agree with the official record are the least likely to be a waste of time.
    waiting = sorted((ref for ref in shown if not seen[ref].reviewed), key=lambda ref: (seen[ref].official != "agrees", ref))
    chosen: list[RoundRef] = []
    while len(confirmed) + len(chosen) < 3 or len({ref.map_game_id for ref in (*confirmed, *chosen)}) < 2:
        maps = {ref.map_game_id for ref in (*confirmed, *chosen)}
        fresh = [ref for ref in waiting if ref not in chosen]
        new_map = [ref for ref in fresh if ref.map_game_id not in maps]
        if not fresh or (len(maps) < 2 and not new_map):
            return ()  # Not enough rounds or maps, whoever confirms them.
        chosen.append((new_map if len(maps) < 2 else fresh)[0])
    return tuple(sorted(chosen))


def _finish(row: _Tested, passed: bool, chosen: bool, without: Optional[Tuple[_Tested, bool]],
            seen: Mapping[RoundRef, HabitRound]) -> Finding:
    finding, direction = row.finding, row.direction if passed else None
    finding = replace(finding, stands_out=direction, chance=row.chance if row.smallest < 1 else None)
    size = f"{finding.total} {finding.unit}" if finding.total != 1 else f"1 {finding.unit[:-1]}"
    size += f" on {finding.maps} maps" if finding.maps != 1 else " on 1 map"
    fits = f"The true rate could be {_range_in_ten(finding.count, finding.total)}."
    if direction:
        sureness = f"Unlikely to be luck ({size}). {fits}"
    elif finding.total < SMALL_SAMPLE:
        sureness = f"Small sample ({size}): this says little yet."
    elif row.not_compared:
        sureness = f"{row.not_compared}, so this was not checked against luck ({size}). {fits}"
    else:
        sureness = f"Could be luck ({size}). {fits}"
    # A pattern is what stands out. How it is named then follows CONTEXT.md: Rounds and Map Games that show it.
    tell, to_confirm, shown = None, (), finding.pattern_rounds
    if direction and finding.behavior:
        confirmed = [ref for ref in shown if seen[ref].reviewed]
        if len(confirmed) >= 3 and len({ref.map_game_id for ref in confirmed}) >= 2:
            tell = "confirmed_tell"
        elif len(shown) >= 2:
            tell, to_confirm = "candidate_tell", _to_confirm(shown, seen)
    reviewed_only = _reviewed_only(finding, direction, without)
    counted = finding.reviewed + finding.not_reviewed
    checked = [f"A person reviewed {finding.reviewed} of the {counted} rounds behind this, "
               f"and {finding.agrees} agree with the official record."]
    checked += {
        "flips": ["Without the rounds nobody reviewed, this would point the other way."],
        "fades": ["Without the rounds nobody reviewed, this would no longer stand out."],
        "nothing": ["Without the rounds nobody reviewed, nothing is left of this."],
    }.get(reviewed_only or "", [])
    if tell == "candidate_tell":
        if to_confirm:
            checked.append("The app read rounds behind this that nobody reviewed, so this stays a Candidate Tell until a "
                           f"person confirms {len(to_confirm)} more.")
        else:
            checked.append("It is a Candidate Tell: that takes fewer rounds and maps than a Confirmed Tell.")
    kind = next((kind for kind in _KINDS if kind.name == finding.kind), None)
    advice = finding.suggestion
    if finding.kind == "second_half":
        advice = {"often": "Consider that they get stronger after the change of sides, and keep something for it.",
                  "seldom": "Consider that they get weaker after the change of sides, so a poor first half is not the end."
                  }.get(direction or "")
    elif finding.kind == "rounds_won" and finding.scope == Scope():
        advice = None  # "They win a lot" gives no round to prepare more than another.
    elif kind:
        advice = kind.often if direction == "often" else kind.seldom
    return replace(finding, sureness=sureness, tell=tell, to_confirm=to_confirm, reviewed_only=reviewed_only,
                   checked=" ".join(checked), suggestion=(advice or None) if chosen else None)


def _reasons(left_out: Mapping[str, int]) -> Tuple[Tuple[str, int], ...]:
    return tuple(sorted(((reason, count) for reason, count in left_out.items() if count), key=lambda row: (-row[1], row[0])))


def _sentence(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}." if text else ""


@lru_cache(maxsize=4096)
def _key(name: Optional[str]) -> str:
    return " ".join(name.split()).casefold() if name else ""


def _other(role: str) -> str:
    return OPPONENT if role == TARGET else TARGET


def _other_side(side: str) -> str:
    return "defense" if side == "attack" else "attack"
