"""What a team does, found by counting rounds and kills.

Plain rounds and kills go in, findings come out. Nothing here reads a database, a file or a page.

When a finding stands out: luck would seldom give a gap this big. RULE says what each kind is held against. The limit
is shared over all the findings of the report that have enough rounds to be compared.

What the limit assumes: two equal teams, of which one can have a better day on a map or win several rounds in a row.
It was set on made-up maps whose loser wins about 7 rounds, as in the six recorded map scores of this repository.
Maps that are more one-sided than that give more false highlights.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache, partial
from math import comb, sqrt
from typing import Callable, Collection, Iterable, Mapping, Optional, Sequence, Tuple, Union

from ..round_facts import Spike
from .aggregate import RoundContext, RoundRef, Scope

TARGET, OPPONENT = "target_team", "opponent"
SIDES = ("attack", "defense")
ANSWER_MS = 5_000  # The same time as a trade in the killfeed reader.
LATE_MS = 5_000  # A kill that is not exact happened at most this much earlier: LOOK_BACK_MS of the killfeed reader.
TEAM_SIZE = 5
ROUNDS_PER_HALF = 12
REGULAR_ROUNDS = 2 * ROUNDS_PER_HALF
MAX_HIGHLIGHTS = 5
LUCK_LIMIT = 0.03  # Stricter than 1 in 20, because the rounds of one map hang together and the tests do not know that.
SMALL_SAMPLE = 10  # Fewer cases than this are never highlighted, and nothing is compared with fewer.

RULE = (
    "A finding stands out when luck would seldom give a gap this big. A finding over all rounds is held against the "
    "opponent. One about one side or one map is held against the opponent and also against the team's own other rounds. "
    "An early or late first kill on attack is held against the opponent's attack rounds, a player against an equal share "
    "of five and the opponent's top player, and second halves against first halves and the opponent. "
    "Rounds won over all maps or on one map are the score: they are never highlighted, and neither is anything "
    "seen on one map only. "
    "In made-up matches between equal teams, at most 1 of 20 reports had a highlight. That holds for maps as one-sided "
    "as 13 to 7 on average; more one-sided maps can give more."
)
# Only said where the Spike was read.
PLANT_RULE = (
    " Only the attackers can plant, so a finding about plants is held against the opponent alone, and only when both teams "
    "have such rounds on two maps. How often they plant is held against its attack rounds, and when they plant and whether "
    "they win afterwards against its plants. On which site they plant and how a round with a plant ended are only counted, "
    "and so are the rounds in which the other team planted, because the finding about their own plants compares the same numbers."
)

NO_WINNER = "the winner is not known"
NO_SIDE = "the side is not known"
SIDES_DISAGREE = "the rounds of this half do not agree about the side"
NOT_COMPLETE = "a kill that matters here may be missing"
UNSURE_KILL = "a kill that matters here has no name or is not certain"
OTHER_DEATH = "the first death was not a kill by the other team"
NO_START = "the start of live play is not known"
NO_END = "the moment the round was decided is not known"
NOT_ANSWERABLE = "no teammate could have answered the team's first death"
CAME_BACK = "a player died twice, so the number of players left is not certain"
ONE_MAP = "This was seen on one map only"
ONE_MAP_OF_BOTH = "Fewer than two maps show a difference between the teams"
ONLY_COUNTED = "This is only counted"
SITES_ONLY_COUNTED = "This is only counted: a team can like one site on one day"
CUT_SHORT = "the round was over before 5 seconds had passed"
TIME_NOT_EXACT = "the time of a kill that matters here is not exact"
SPIKE_NOT_READ = "the app has not read the Spike in this round"
PLANT_UNKNOWN = "the app could not tell whether the Spike was planted"
PLANT_TIME_UNKNOWN = "the app could not tell when the Spike was planted"
SITE_UNKNOWN = "the app could not tell on which site the Spike was planted"
ENDING_UNKNOWN = "the app could not tell how the round ended"
ENDING_DOES_NOT_FIT = "how the round ended does not fit who won it"
PLANT_BEFORE_START = "the Spike was planted before live play started, as far as the app could tell"
PLANT_TOO_LATE = "the Spike was planted after the round was decided"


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
    exact: bool = True  # False when the kill can have happened some seconds earlier.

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
    default says that nothing is known. Every value comes from its best source: a person, then the official record, then
    the app. So a round that differs from the record still counts with the values that are given here.
    """

    context: RoundContext
    kills: Tuple[HabitKill, ...] = ()
    kills_known_until_ms: Optional[int] = 0
    live_start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    reviewed: bool = False
    # Against the official record: "agrees", "app_differs" (the app read something else), "person_differs" (a person said
    # something else) or "not_compared".
    official: str = "not_compared"
    first_kill_unknown: Optional[str] = None  # Why the first kill is not known, where the source of the round says so.
    first_kill_id: Optional[str] = None  # The first kill, where a person said which one it was. Its time can be late.
    plant: Optional[Spike] = None  # None: this round was never read for the Spike.

    def __post_init__(self) -> None:
        if self.official not in {"agrees", "app_differs", "person_differs", "not_compared"}:
            raise ValueError("a round agrees with the official record, differs from it or is not compared with it")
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
    left_out_rounds: Tuple[Tuple[str, Tuple[RoundRef, ...]], ...]  # Why, and which.
    reviewed: int  # Rounds a person reviewed, of the rounds counted here.
    agrees: int  # Rounds that agree with the official record.
    app_differs: int  # Rounds that the app read differently from it.
    person_differs: int  # Rounds in which a person said something else than it.
    not_reviewed: int
    behavior: bool
    chance: Optional[float] = None
    stands_out: Optional[str] = None  # "often" or "seldom"
    fragile: bool = False  # Whether it would no longer stand out with one or two of its rounds the other way.
    sureness: str = ""
    tell: Optional[str] = None
    label: str = ""  # The Tell in words, with what weakens it.
    # The fewest rounds a person has to confirm before a Candidate Tell is a Confirmed Tell. The same for a result that
    # stands out, which is never a Tell.
    to_confirm: Tuple[RoundRef, ...] = ()
    # What is left without the rounds nobody reviewed: "holds", "fades" (no longer stands out), "flips", "other_player"
    # (another one leads) or "nothing".
    # None when every round was reviewed.
    reviewed_only: Optional[str] = None
    checked: str = ""  # The four fields above in words.
    suggestion: Optional[str] = None

    @property
    def pattern_rounds(self) -> Tuple[RoundRef, ...]:
        """The rounds that show the pattern: for something the team seldom does, those without it."""

        return self.other_rounds if self.stands_out == "seldom" else self.rounds

    @property
    def left_out(self) -> Tuple[Tuple[str, int], ...]:
        return tuple((reason, len(rounds)) for reason, rounds in self.left_out_rounds)


@dataclass(frozen=True)
class HabitReport:
    team: str
    highlights: Tuple[Finding, ...]
    findings: Tuple[Finding, ...]  # The rest, in reading order.
    rounds: int
    maps: int
    compared: int  # Findings with enough rounds to be compared.
    # The kinds that no round answers although they came up, each with the rounds that are left out and why.
    unanswered: Tuple[Tuple[str, Tuple[Tuple[str, Tuple[RoundRef, ...]], ...]], ...] = ()
    why_none: Optional[str] = None  # Why nothing is highlighted.
    rule: str = RULE


# One team's view of one round -------------------------------------------------------------------

# True or False counts. None: the question does not come up in this round. A text: left out, and why.
Answer = Union[bool, None, str]


class _View:
    def __init__(self, row: HabitRound, us: str, cuts: Optional[Tuple[int, int]],
                 plant_cuts: Optional[Tuple[int, int]] = None) -> None:
        self.row, self.us, self.cuts, self.plant_cuts = row, us, cuts, plant_cuts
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

        if self.row.first_kill_unknown:
            return self.row.first_kill_unknown
        if self.row.first_kill_id:
            return next(kill for kill in self.row.kills if kill.id == self.row.first_kill_id)
        first = self.row.kills[0] if self.row.kills else None
        # Once the round is decided, a kill is no longer its first.
        if first is None or (self.row.end_ms is not None and first.time_ms > self.row.end_ms):
            return self.never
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
        """Each death of this team, with its answer, None, or why it has none that counts.

        The last row has no death when some of the round's last deaths may be missing.
        """

        if self.row.end_ms is None:
            return NO_END
        rows: list[Tuple[Optional[HabitKill], Union[HabitKill, None, str]]] = []
        kills = self.row.kills
        for death in kills:
            if death.time_ms > self.row.end_ms or not self.row.knows(min(death.time_ms + ANSWER_MS, self.row.end_ms)):
                break
            near = [kill for kill in kills if kill.time_ms <= death.time_ms + ANSWER_MS]
            if death.victim_role is None or not death.certain or any(not kill.sure for kill in near):
                if death.victim_role != _other(self.us):
                    rows.append((death, UNSURE_KILL))
                continue
            if death.victim_role != self.us:
                continue
            # A time that can be some seconds late says nothing about 5 seconds.
            if not death.exact or any(not kill.exact and 0 < kill.time_ms - death.time_ms <= ANSWER_MS + LATE_MS for kill in kills):
                rows.append((death, TIME_NOT_EXACT))
                continue
            before = [kill for kill in kills if kill.time_ms < death.time_ms]
            killer_dead = any(_key(kill.victim) == _key(death.killer) and kill.victim_role == death.killer_role
                              for kill in before)
            fallen = {_key(kill.victim) for kill in near if kill.time_ms <= death.time_ms and kill.victim_role == self.us}
            if not death.by_enemy or killer_dead or len(fallen) >= TEAM_SIZE:
                rows.append((death, NOT_ANSWERABLE))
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
        """The deaths a teammate could answer, only when no death of the round can be missing."""

        if isinstance(self.deaths, str):
            return self.deaths
        return self.never or tuple(row for row in self.deaths if row[1] != NOT_ANSWERABLE)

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
    first = deaths[0][0]
    # Of two deaths in the same moment either can be the first.
    level = {answer if isinstance(answer, str) else answer is not None
             for death, answer in deaths if death is first or (death and first and death.time_ms == first.time_ms)}
    return level.pop() if len(level) == 1 else UNSURE_KILL


def _opening_time(view: _View) -> Union[int, None, str]:
    first = view.opening
    if not isinstance(first, HabitKill):
        return first
    if not first.exact:
        return TIME_NOT_EXACT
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


def _planted(view: _View) -> Union[bool, str]:
    """Whether the attackers planted while the round was still open, whichever team they are.

    A plant after that says nothing about the attack. To call it "no plant" would be wrong too, so the round is left out.
    """

    plant, end = view.row.plant, view.row.end_ms
    if plant is None:
        return SPIKE_NOT_READ
    if plant.planted is None:
        return plant.unknown.get("planted", PLANT_UNKNOWN)
    if plant.planted and plant.plant_ms is not None and end is not None and plant.plant_ms > end:
        return PLANT_TOO_LATE
    return plant.planted


def _plant_time(view: _View) -> Union[int, None, str]:
    planted = _planted(view)
    if planted is not True:
        return planted or None
    time, start = view.row.plant.plant_ms, view.row.live_start_ms
    if time is None:
        return view.row.plant.unknown.get("time", PLANT_TIME_UNKNOWN)
    return NO_START if start is None else PLANT_BEFORE_START if start > time else time - start


def _when(side: str, asked: Callable[[_View], Answer], *, plant: bool = True) -> Callable[[_View], Answer]:
    """The answer in the rounds in which this team is on that side. With `plant`, only in those with a plant."""

    def answer(view: _View) -> Answer:
        planted = _planted(view) if plant else True
        value = planted or None if planted is not True else asked(view)
        if value is None or view.side is None:
            return None if value is None else NO_SIDE
        return value if view.side == side else None

    return answer


def _plant_pace(early: bool) -> Callable[[_View], Answer]:
    def answer(view: _View) -> Answer:
        time = _plant_time(view)
        if not isinstance(time, int) or view.plant_cuts is None:
            return time if isinstance(time, str) else None
        return time <= view.plant_cuts[0] if early else time > view.plant_cuts[1]

    return answer


# How a round with a plant can end, and whether the attackers won it. It goes on when the attackers are dead: they lose
# only by a defuse.
_AFTER_A_PLANT = {("detonation", True), ("defuse", False), ("elimination", True)}


def _ended_by(ending: str) -> Callable[[_View], Answer]:
    def answer(view: _View) -> Answer:
        plant = view.row.plant
        if plant.ending is None:
            return plant.unknown.get("ending", ENDING_UNKNOWN)
        if isinstance(view.won, str):
            return view.won
        # Of the attackers, since only their rounds are asked.
        return plant.ending == ending if (plant.ending, view.won) in _AFTER_A_PLANT else ENDING_DOES_NOT_FIT

    return answer


def _site(view: _View) -> str:
    return view.row.plant.site or view.row.plant.unknown.get("site", SITE_UNKNOWN)


_site_known = _when("attack", lambda view: True if view.row.plant.site else _site(view))


@lru_cache(maxsize=None)
def _planted_on(site: str) -> Callable[[_View], Answer]:
    return _when("attack", lambda view: view.row.plant.site == site if view.row.plant.site else _site(view))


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
    mirrors: bool = False  # Over all rounds the opponent's number of another finding says the same.
    sides: Tuple[Optional[str], ...] = (None, *SIDES)
    often: str = ""
    seldom: str = ""
    only_counted: str = ""  # Why it is never held against luck.


# Each suggestion follows from its finding alone: the app knows no positions, abilities, money or plans.
_KINDS = (
    _Kind("rounds_won", "won", _won, "{team} won {n} of {of} {rounds}{where}.", shared=True,
          often="Consider giving these rounds the most time when you prepare.",
          seldom="Consider these the rounds where you can expect the most, and watch the ones they lost first."),
    _Kind("first_of_half", "half_start", _first_of_half, "{team} won {n} of {of} first rounds of a half{on}{where}.",
          shared=True,
          often="Consider extra preparation for the first round of each half.",
          seldom="Consider the first round of each half a good chance, and watch how they lost these."),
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
          "{team} won {n} of {of} {rounds}{where} in which it was the first to have one player more "
          "after both teams had lost someone.",
          often="Consider practising these endings from one player down.",
          seldom="Remind your players that one player down is still open against this team."),
    _Kind("won_with_one_fewer", "few_left", _won_when(_one_more, False),
          "{team} won {n} of {of} {rounds}{where} in which it was the first to have one player fewer "
          "after both teams had lost someone.",
          mirrors=True,
          often="Consider practising how you finish rounds with one player more, since they often turn these.",
          seldom="Consider watching how they lose these rounds, since they seldom turn one."),
    _Kind("won_with_last_player", "last_player", _won_when(_last_player_first, True),
          "{team} won {n} of {of} {rounds}{where} in which it was the first team down to its last player.",
          often="Consider practising how you finish against one last player.",
          seldom="Keep it simple against their last player: they seldom win from there."),
)

# Asked only where the Spike was read.
_PLANT_KINDS = (
    _Kind("planted", "plant", _when("attack", _planted, plant=False), "{team} planted the Spike in {n} of {of} {rounds}.",
          behavior=True, sides=("attack",),
          often="Consider practising rounds in which the Spike is already planted, since they often get it down.",
          seldom="Consider watching how these attacks end before a plant, since they seldom get the Spike down."),
    _Kind("won_after_plant", "after_plant", _when("attack", _won), "{team} won {n} of {of} rounds in which it planted the Spike.",
          sides=("attack",),
          often="Consider doing more to stop the plant itself, since they often win once the Spike is down.",
          seldom="Remind your players that a plant by this team does not lose the round."),
    _Kind("won_after_other_plant", "after_other_plant", _when("defense", _won),
          "{team} won {n} of {of} rounds in which the other team planted the Spike.", sides=("defense",),
          only_counted="The finding about their own plants compares the same numbers"),
    _Kind("plant_early", "plant_time", _when("attack", _plant_pace(True)),
          "The plant came early (within {plant_early}) in {n} of {of} rounds in which {team} planted the Spike.",
          behavior=True, sides=("attack",),
          often="Consider being ready for an early plant when they attack.",
          seldom="Consider not expecting an early plant when they attack."),
    _Kind("plant_late", "plant_time", _when("attack", _plant_pace(False)),
          "The plant came late (after {plant_late}) in {n} of {of} rounds in which {team} planted the Spike.",
          behavior=True, sides=("attack",),
          often="Consider staying patient when they attack, since their plants tend to come late.",
          seldom="Consider being ready before the late part of the round, since their plants seldom come late."),
    _Kind("plant_exploded", "after_plant", _when("attack", _ended_by("detonation")),
          "The Spike exploded in {n} of {of} rounds in which {team} planted it.", sides=("attack",), only_counted=ONLY_COUNTED),
    _Kind("plant_defused", "after_plant", _when("attack", _ended_by("defuse")),
          "The other team defused the Spike in {n} of {of} rounds in which {team} planted it.", sides=("attack",),
          only_counted=ONLY_COUNTED),
    _Kind("plant_won_by_kills", "after_plant", _when("attack", _ended_by("elimination")),
          "{team} won by killing everybody in {n} of {of} rounds in which it planted the Spike.", sides=("attack",),
          only_counted=ONLY_COUNTED),
)
PLANT_SITE = "plant_site"  # One finding for each site of a map, see _site_findings.
# Nobody can check these yet: a person who confirms a round is not asked about the Spike, and the record is not compared.
UNCHECKED_KINDS = frozenset({kind.name for kind in _PLANT_KINDS} | {PLANT_SITE})


# What each kind asks, for when no round answers it.
KIND_ASKS = {
    "rounds_won": "how many rounds they win", "first_of_half": "how they do in the first round of a half",
    "first_kill": "who gets the first kill", "won_after_first_kill": "how they do after getting the first kill",
    "won_after_first_death": "how they do after losing the first player",
    "first_kill_early": "how often the first kill comes early when they attack",
    "first_kill_late": "how often the first kill comes late when they attack",
    "first_death_answered": "whether they answer their first death",
    "won_with_one_more": "how they do with one player more", "won_with_one_fewer": "how they do with one player fewer",
    "won_with_last_player": "how they do with their last player", "second_half": "how they do in second halves",
    "planted": "how often they plant the Spike", "won_after_plant": "how they do after planting the Spike",
    "won_after_other_plant": "how they do after the other team planted the Spike",
    "plant_early": "how often they plant early", "plant_late": "how often they plant late",
    "plant_exploded": "how often the Spike explodes after they planted it",
    "plant_defused": "how often the other team defuses the Spike after they planted it",
    "plant_won_by_kills": "how often they win by killing everybody after they planted the Spike",
    PLANT_SITE: "on which site they plant",
}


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
    left_out: dict[str, list[RoundRef]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.yes) + len(self.no)

    @property
    def pair(self) -> Tuple[int, int]:
        return len(self.yes), self.total


def _leave_out(left_out: dict[str, list[RoundRef]], reason: str, view: _View) -> None:
    left_out.setdefault(reason, []).append(view.ref)


def _all_left_out(left_out: Mapping[str, Sequence[RoundRef]]) -> int:
    return sum(map(len, left_out.values()))


def _count(views: Iterable[_View], answer: Callable[[_View], Answer]) -> _Count:
    result = _Count()
    for view in views:
        if answer not in view.asked:
            view.asked[answer] = answer(view)
        value = view.asked[answer]
        if isinstance(value, str):
            _leave_out(result.left_out, value, view)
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


def _maps_that_tell(ours: _Count, theirs: _Count) -> int:
    """How many Map Games have such rounds of both teams, and not the same answer in all of them."""

    mine, other, yes, no = ({view.ref.map_game_id for view in views} for views in (
        (*ours.yes, *ours.no), (*theirs.yes, *theirs.no), (*ours.yes, *theirs.yes), (*ours.no, *theirs.no)))
    return len(mine & other & yes & no)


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
    # The same finding judged again with these of its rounds the other way.
    turned: Optional[Callable[[Collection[RoundRef]], "_Tested"]] = None

    def passes(self, limit: float) -> bool:
        return self.smallest <= limit and self.chance <= limit


def _too_thin(cases: Iterable[Tuple[str, int, int]]) -> str:
    """Why these cannot be compared, if so. Each is whose they are, how many, and how many rounds were left out.

    Rounds whose kills are all known are not a fair pick of all rounds: a busy round is read whole less often.
    """

    cases = tuple(cases)
    for whose, total, left_out in cases:
        if left_out > total:
            return f"More than half of the rounds that could count for {whose} were left out"
    for whose, total, _ in cases:
        if total < SMALL_SAMPLE:
            return f"There are fewer than {SMALL_SAMPLE} cases for {whose}"
    return ""


def _judge(finding: Finding, tests: Sequence[Optional[_Tails]]) -> _Tested:
    """All comparisons must point the same way, so the weakest one counts."""

    if not tests or any(test is None for test in tests):
        return _Tested(finding)
    high, low, most, least = (max(test[at] for test in tests if test) for at in range(4))
    return _Tested(finding, min(1.0, 2 * min(high, low)), min(1.0, 2 * min(most, least)),
                   "often" if high < low else "seldom")


# The report -------------------------------------------------------------------------------------


def find_habits(rounds: Iterable[HabitRound], *, said_elsewhere: Collection[str] = ()) -> HabitReport:
    """Every finding about the Target Team of these Rounds, at most five of them highlighted.

    Machine-read Rounds count. A finding says how many of its Rounds a person reviewed. It is a Candidate Tell at most
    until enough of them are, and while the reviewed ones say the opposite. Kinds that are said elsewhere are not looked at.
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
    used = _with_known_sides(given)
    disputed = {row.context.ref for row, was in zip(used, given) if row.context.side != was.context.side}
    team = given[0].context.target_team

    times = sorted(time for row in used if isinstance(time := _opening_time(_View(row, TARGET, None)), int))
    cuts = _thirds(times)
    plants = any(row.plant is not None for row in used)
    plant_cuts = _thirds(sorted(time for row in used if isinstance(time := _plant_time(_View(row, TARGET, None)), int)))
    names = {_key(row.context.opponent): row.context.opponent for row in used}
    words = _Words(team, next(iter(names.values())) if len(names) == 1 else "The opponents", cuts, used, disputed, frozenset(said_elsewhere),
                   (*_KINDS, *(_PLANT_KINDS if plants else ())), plant_cuts)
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
        row.finding.id: _finish(row, row in passed, row in chosen, without.get(_question(row.finding)), seen,
                                row in passed and _is_fragile(row, limit, seen))
        for row in tested
    }
    maps = len({row.context.map_game_id for row in used})
    with_facts = {ref.map_game_id for row in tested for ref in (*row.finding.rounds, *row.finding.other_rounds)}
    return HabitReport(
        team,
        tuple(finished[row.finding.id] for row in chosen),
        tuple(finished[row.finding.id] for row in tested if row not in chosen),
        len(used),
        maps,
        compared,
        _unanswered(used, words),
        None if chosen else _why_none(len(with_facts), compared, used),
        RULE + PLANT_RULE if plants else RULE,
    )


def _thirds(times: Sequence[int]) -> Optional[Tuple[int, int]]:
    """Where the first and the second third of these times end, in whole seconds, so that the second the page shows is the limit."""

    if len(times) < 3:
        return None
    early, late = (max(1, round(times[(part * len(times) - 1) // 3] / 1000)) * 1000 for part in (1, 2))
    return early, late


def _unanswered(used: Sequence[HabitRound], words: _Words) -> Tuple[Tuple[str, Tuple[Tuple[str, Tuple[RoundRef, ...]], ...]], ...]:
    views = [_View(row, TARGET, words.cuts, words.plant_cuts) for row in used]
    late = [view for view in views if ROUNDS_PER_HALF < view.number <= REGULAR_ROUNDS]
    counts = [(kind.name, _count(views, kind.answer)) for kind in words.kinds if kind.name not in words.said_elsewhere]
    # A site is one of its map, so each map is a question of its own.
    sites = [(PLANT_SITE, _count((view for view in views if _on_map(view, scope)), _site_known))
             for scope in _scopes(used) if scope.official_map and words.asks_plants]
    return tuple((name, _reasons(count.left_out)) for name, count in (*counts, ("second_half", _count(late, _won)), *sites)
                 if not count.total and count.left_out)


def _is_fragile(row: _Tested, limit: float, seen: Mapping[RoundRef, HabitRound]) -> bool:
    """Whether one or two misread rounds could be all that makes it stand out. What a person confirmed is not misread."""

    turned: list[RoundRef] = []
    pattern = row.finding.rounds if row.direction == "often" else row.finding.other_rounds
    for _ in range(2):
        # Rounds of one half of a map all weigh the same, so one of each half is enough to try.
        halves = {_half(seen[ref].context): ref for ref in pattern
                  if not (seen[ref].reviewed and row.finding.kind not in UNCHECKED_KINDS) and ref not in turned}
        if not row.turned or not halves:
            return False
        tried = [(row.turned([*turned, ref]), ref) for ref in halves.values()]
        if any(not again.passes(limit) or again.direction != row.direction for again, _ in tried):
            return True
        turned.append(max(tried, key=lambda item: item[0].chance)[1])
    return False


def _turned(count: _Count, rounds: Collection[RoundRef]) -> _Count:
    """The same count with these rounds the other way."""

    return _Count([view for view in count.yes if view.ref not in rounds] + [view for view in count.no if view.ref in rounds],
                  [view for view in count.no if view.ref not in rounds] + [view for view in count.yes if view.ref in rounds])


def _why_none(maps: int, compared: int, used: Sequence[HabitRound]) -> str:
    if not maps:
        return "Nothing is highlighted. No round answers any of the questions that are asked here."
    if maps < 2:
        return ("Nothing is highlighted. All rounds that count are from one map, and one map cannot tell a habit from one good or bad day. "
                "Add another map of this team.")
    if compared:
        fits = "One finding" if compared == 1 else f"{compared} findings"
        text = (f"Nothing is highlighted. {fits} had enough rounds to be held against luck, and luck could explain "
                f"{'it' if compared == 1 else 'every one of them'}.")
    else:
        text = ("Nothing is highlighted. No finding could tell a habit from luck. That takes at least two maps, at least "
                f"{SMALL_SAMPLE} cases on both sides of the comparison, and no more rounds left out than counted.")
    unknown = _all_left_out(_count((_View(row, TARGET, None) for row in used), _first_kill).left_out)
    if 2 * unknown > len(used):
        text += f" In {unknown} of {len(used)} rounds the first kill is not known, so little can be said about kills."
    return text


def _all_findings(used: Sequence[HabitRound], words: _Words) -> tuple[list[_Tested], float, int]:
    ours = [_View(row, TARGET, words.cuts, words.plant_cuts) for row in used]
    theirs = [_View(row, OPPONENT, words.cuts, words.plant_cuts) for row in used]
    tested: list[_Tested] = []
    for scope in _scopes(used):
        for kind in (kind for kind in words.kinds if kind.name not in words.said_elsewhere):
            row = _finding(kind, scope, ours, theirs, words)
            if row:
                tested.append(row)
        tested.extend(_death_findings(scope, ours, theirs, words))
        tested.extend(_player_findings(scope, ours, theirs, words))
        if scope.official_map and words.asks_plants:
            tested.extend(_site_findings(scope, ours, theirs, words))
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
        # One side of one map is one run of rounds, or a few: too little to hold against anything.
        *(Scope(official_map=name) for name in maps),
    )


def _on_map(view: _View, scope: Scope) -> bool:
    return scope.official_map is None or view.row.context.official_map == scope.official_map


def _inside(view: _View, scope: Scope) -> bool:
    return _on_map(view, scope) and scope.side in (None, view.side)


def _finding(kind: _Kind, scope: Scope, ours: Sequence[_View], theirs: Sequence[_View],
             words: _Words) -> Optional[_Tested]:
    if scope.side not in kind.sides:
        return None
    mine = _count((view for view in ours if _inside(view, scope)), kind.answer)
    if not mine.total:
        return None
    if scope.side:
        # Only where the question comes up at all.
        words.without_side(mine.left_out, (view for view in ours if _on_map(view, scope) and kind.answer(view) is not None))
    other = _count((view for view in theirs if _inside(view, scope)), kind.answer)
    # A side is held against the other side, a map against the other maps.
    if scope.official_map:
        rest = [view for view in ours if not _on_map(view, scope) and scope.side in (None, view.side)]
    else:
        rest = [view for view in ours if scope.side and view.side == _other_side(scope.side)]
    elsewhere = _count(rest, kind.answer)
    finding = _make(
        kind.name, kind.topic, scope, mine, behavior=kind.behavior,
        sentence=words.fill(kind.sentence, mine.pair, scope),
        comparison=words.compare(mine.pair, elsewhere.pair, other.pair, scope, same_rounds=kind.name not in UNCHECKED_KINDS),
        elsewhere=elsewhere.pair, opponent=other.pair,
    )
    if finding.maps < 2:
        return _Tested(finding, not_compared=ONE_MAP)
    if kind.only_counted:
        return _Tested(finding, not_compared=kind.only_counted)
    # A map on which one team has no such round, or where every one was the same, says nothing about luck.
    if kind.name in UNCHECKED_KINDS and _maps_that_tell(mine, other) < 2:
        return _Tested(finding, not_compared=ONE_MAP_OF_BOTH)
    # The rounds won over all maps or on one of them are the score. One good day can decide it, and the coach knows it.
    score = kind.name == "rounds_won" and not scope.side
    if score or (kind.mirrors and not scope.side):
        return _Tested(finding)
    # The first kill when the other team attacks is the opponent's pace, so there is no other side to hold it to.
    alone = scope == Scope() or (kind.sides == ("attack",) and not scope.official_map)
    held = (("this finding", mine), (words.opponent_inside, other), ("the team's other rounds", elsewhere))
    if thin := _too_thin((whose, row.total, _all_left_out(row.left_out)) for whose, row in (held[:2] if alone else held)):
        return _Tested(finding, not_compared=thin)

    def judged(turned: Collection[RoundRef] = ()) -> _Tested:
        # Where a yes of one team is a no of the other, both change.
        ours, theirs = _turned(mine, turned), _turned(other, turned) if kind.shared else other
        if scope.side:
            opponent = _against(ours, theirs, lambda view: view.ref.map_game_id)
            own = [] if alone else [_against(ours, elsewhere, lambda view: view.ref.map_game_id)]
        else:
            opponent = _paired(ours, theirs) if kind.shared or kind.paired else _against(ours, theirs, lambda view: view.side)
            own = [_against(ours, elsewhere, lambda view: view.side)] if scope.official_map else []
        return _judge(finding, [*own, opponent])

    return replace(judged(), turned=judged)


def _site_findings(scope: Scope, ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """How often they planted on each site of this map on which either team planted. The plants of one day hang together."""

    attacks = [[view for view in views if _on_map(view, scope) and view.side == "attack"] for views in (ours, theirs)]
    result = []
    for site in sorted({view.row.plant.site for views in attacks for view in _count(views, _site_known).yes}):
        mine, other = (_count(views, _planted_on(site)) for views in attacks)
        if not mine.total:
            return []
        words.without_side(mine.left_out, (view for view in ours if _on_map(view, scope) and _planted_on(site)(view) is not None))
        finding = _make(
            PLANT_SITE, PLANT_SITE, scope, mine, behavior=True, elsewhere=None, opponent=other.pair,
            sentence=words.fill("{team} planted on {site} in {n} of {of} plants{where}.", mine.pair, scope, site=site),
            comparison=words.compare(mine.pair, (0, 0), other.pair, scope, same_rounds=False))
        result.append(_Tested(replace(finding, id=f"{finding.id}/site={site}"), not_compared=SITES_ONLY_COUNTED))
    return result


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

    def judged(turned: Collection[RoundRef] = ()) -> _Tested:
        ours = _turned(mine, turned)
        return _judge(finding, [_against(ours, before, lambda view: view.side), _paired(ours, _turned(other, turned))])

    held = (("this finding", mine), ("first halves", before), (words.opponent_inside, other))
    thin = ONE_MAP if len({view.ref.map_game_id for view in (*mine.yes, *mine.no)}) < 2 else _too_thin(
        (whose, row.total, _all_left_out(row.left_out)) for whose, row in held)
    finding = _make("second_half", "second_half", Scope(), mine, behavior=False,
                    sentence=words.fill("{team} won {n} of {of} rounds in second halves.", mine.pair, Scope()),
                    comparison=text, elsewhere=before.pair, opponent=other.pair)
    return [_Tested(finding, not_compared=thin) if thin else replace(judged(), turned=judged)]


def _death_findings(scope: Scope, ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """All deaths, not only the first of a round. Several can come from one round, so luck is not worked out."""

    totals = []
    for views in (ours, theirs):
        answered, rows, left_out = 0, [], {}
        for view in (view for view in views if _inside(view, scope)):
            if isinstance(view.all_deaths, str):
                _leave_out(left_out, view.all_deaths, view)
                continue
            known = [(view, death, answer) for death, answer in view.all_deaths if death and not isinstance(answer, str)]
            for reason in {answer for _, answer in view.all_deaths if isinstance(answer, str)}:
                _leave_out(left_out, reason, view)
            answered += sum(answer is not None for _, _, answer in known)
            rows.extend(known)
        totals.append((answered, rows, left_out))
    (answered, rows, left_out), (other, other_rows, _) = totals
    if not rows:
        return []
    yes = [view for view, _, answer in rows if answer is not None]
    no = [view for view, _, answer in rows if answer is None]
    if scope.side:
        words.without_side(left_out, (view for view in ours if _on_map(view, scope)))
    return [_Tested(_from_kills(
        "deaths_answered", "answers", scope, yes, no, left_out,
        sentence=words.fill("Of the {of} deaths of {team} that a teammate could answer{when}{where}, {n} were answered within 5 seconds.",
                            (answered, len(rows)), scope),
        comparison=_sentence(f"{words.opponent}{_on(scope)}: {other} of {len(other_rows)}") if other_rows else "",
        opponent=(other, len(other_rows)),
    ))]


_PLAYER_KINDS = (
    ("first_kill_by", "{team} got {n} of its {of} first kills{when}{where} from {player}.",
     "Consider making sure every player knows that {player} is the one who most often gets their first kill."),
    ("first_death_of", "In {n} of the {of} {rounds}{where} in which {team} lost the first player, that was {player}.",
     "Consider watching these rounds to see how {player} is caught first."),
    ("answers_by", "{team} got {n} of its {of} answers to a teammate's death{when}{where} from {player}.", ""),
    ("unanswered_death_of", "Of the {of} deaths of {team} that a teammate could answer but did not{when}{where}, {n} were of {player}.", ""),
)


def _player_findings(scope: Scope, ours: Sequence[_View], theirs: Sequence[_View], words: _Words) -> list[_Tested]:
    """The one player with the most, against an equal share of five and against the opponent's top player."""

    result = []
    for name, sentence, advice in _PLAYER_KINDS:
        if name in words.said_elsewhere:
            continue
        kills, left_out = _named(name, (view for view in ours if _inside(view, scope)))
        other, other_left_out = _named(name, (view for view in theirs if _inside(view, scope)))
        if not kills:
            continue
        if scope.side:
            words.without_side(left_out, (view for view in ours if _on_map(view, scope)))
        shares = Counter(_key(player) for _, _, player in kills)
        top = min(shares, key=lambda key: (-shares[key], key))
        count, total = shares[top], len(kills)
        shown = next(player for _, _, player in kills if _key(player) == top)
        others = Counter(_key(player) for _, _, player in other)
        most = max(others.values(), default=0)
        finding = _from_kills(
            name, name, replace(scope, player=shown),
            [view for view, _, player in kills if _key(player) == top],
            [view for view, _, player in kills if _key(player) != top], left_out,
            sentence=words.fill(sentence, (count, total), scope, player=shown),
            comparison=_sentence(f"The top player of {words.opponent_inside}{_on(scope)}: {most} of {len(other)}") if other else "",
            opponent=(most, len(other)), behavior=True, suggestion=advice.replace("{player}", shown),
        )
        # The answers of one round can hang together, so only what happens once per round is compared.
        if scope != Scope() or not advice:
            result.append(_Tested(finding))
            continue
        thin = ONE_MAP if finding.maps < 2 else _too_thin((
            ("this finding", total, _all_left_out(left_out)), (words.opponent_inside, len(other), _all_left_out(other_left_out))))
        if thin:
            result.append(_Tested(finding, not_compared=thin))
            continue
        judged = partial(_top_player, finding, sorted(shares.values()), len(other), most)
        result.append(replace(judged(), turned=judged))
    return result


def _top_player(finding: Finding, shares: Sequence[int], theirs: int, most: int, turned: Collection[RoundRef] = ()) -> _Tested:
    """shares are the counts of the team's players, the top one last. A round the other way is one of another player."""

    count, total = shares[-1] - len(turned), sum(shares)
    # Every team has somebody who opens more fights than the others. So an equal share is not enough to hold it to.
    high, _, highest, _ = _even(count, total, 1 / TEAM_SIZE)
    above, _, most_above, _ = _same_rate(((total, theirs, count + most),), count)
    # At worst the rounds went to the player who comes next.
    tie = len(shares) > 1 and shares[-2] + len(turned) >= count
    # Five players could have been the top one.
    return _Tested(finding, 1.0 if tie else min(1.0, max(TEAM_SIZE * high, above)),
                   min(1.0, max(TEAM_SIZE * highest, most_above)), "often")


def _named(name: str, views: Iterable[_View]) -> tuple[list[tuple[_View, HabitKill, str]], dict[str, list[RoundRef]]]:
    rows: list[tuple[_View, HabitKill, str]] = []
    left_out: dict[str, list[RoundRef]] = {}
    for view in views:
        if name in ("first_kill_by", "first_death_of"):
            first = view.opening
            if isinstance(first, str):
                _leave_out(left_out, first, view)
            elif first and (first.killer_role == view.us) == (name == "first_kill_by"):
                level = {_key(kill.killer if name == "first_kill_by" else kill.victim)
                         for kill in view.row.kills if kill.time_ms == first.time_ms}
                player = first.killer if name == "first_kill_by" else first.victim
                if len(level) == 1 and player and _key(player):
                    rows.append((view, first, player))
                else:
                    _leave_out(left_out, UNSURE_KILL, view)
            continue
        if isinstance(view.all_deaths, str):
            _leave_out(left_out, view.all_deaths, view)
            continue
        for reason in {answer for _, answer in view.all_deaths if isinstance(answer, str)}:
            _leave_out(left_out, reason, view)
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
    disputed: Collection[RoundRef] = frozenset()  # Rounds whose side the other rounds of the half deny.
    said_elsewhere: Collection[str] = frozenset()
    kinds: Tuple[_Kind, ...] = _KINDS
    plant_cuts: Optional[Tuple[int, int]] = None

    @property
    def asks_plants(self) -> bool:
        return len(self.kinds) > len(_KINDS) and PLANT_SITE not in self.said_elsewhere

    def without_side(self, left_out: dict[str, list[RoundRef]], views: Iterable[_View]) -> None:
        for view in views:
            if view.side is None:
                _leave_out(left_out, SIDES_DISAGREE if view.ref in self.disputed else NO_SIDE, view)

    @property
    def opponent_inside(self) -> str:
        return "the opponents" if self.opponent == "The opponents" else self.opponent

    def fill(self, sentence: str, pair: Tuple[int, int], scope: Scope, player: str = "", site: str = "") -> str:
        games = {row.context.map_game_id for row in self.used if row.context.official_map == scope.official_map}
        where = f" on {scope.official_map}" if scope.official_map else ""
        where += f" ({len(games)} maps)" if len(games) > 1 else ""
        rounds = f"{scope.side} rounds" if scope.side else "rounds"
        early, late, plant_early, plant_late = (
            f"{cut // 1000} second{'s' * (cut != 1000)}" for cut in (*(self.cuts or (0, 0)), *(self.plant_cuts or (0, 0))))
        return sentence.format(team=self.team, player=player, n=pair[0], of=pair[1], rounds=rounds, where=where, on=_on(scope),
                               when=f" in {rounds}" if scope.side else "", early=early, late=late,
                               plant_early=plant_early, plant_late=plant_late, site=site)

    def compare(self, mine: Tuple[int, int], elsewhere: Tuple[int, int], other: Tuple[int, int], scope: Scope, *,
                same_rounds: bool = True) -> str:
        parts = []
        if elsewhere[1]:
            name = "Other maps" if scope.official_map else f"On {_other_side(scope.side or '')}"
            parts.append(f"{name}: {elsewhere[0]} of {elsewhere[1]}")
        # Over the same rounds the opponent's wins are just the rest of ours.
        if other[1] and not (same_rounds and other == (mine[1] - mine[0], mine[1])):
            parts.append(f"{self.opponent}{_on(scope)}: {other[0]} of {other[1]}")
        return " ".join(map(_sentence, parts))


def _on(scope: Scope) -> str:
    return f" on {scope.side}" if scope.side else ""


def _make(name: str, topic: str, scope: Scope, count: _Count, *, behavior: bool, sentence: str,
          comparison: str, elsewhere: Optional[Tuple[int, int]], opponent: Optional[Tuple[int, int]]) -> Finding:
    everything = [*count.yes, *count.no]
    return Finding(
        id=f"{name}:{scope.name}", kind=name, topic=topic, scope=scope, sentence=sentence, comparison=comparison,
        count=len(count.yes), total=count.total, unit="rounds",
        rounds=tuple(sorted(view.ref for view in count.yes)), other_rounds=tuple(sorted(view.ref for view in count.no)),
        maps=len({view.ref.map_game_id for view in everything}),
        elsewhere=elsewhere if elsewhere and elsewhere[1] else None, opponent=opponent if opponent and opponent[1] else None,
        left_out_rounds=_reasons(count.left_out), **_checks(everything),
        behavior=behavior,
    )


def _from_kills(name: str, topic: str, scope: Scope, yes: Sequence[_View], no: Sequence[_View],
                left_out: Mapping[str, Sequence[RoundRef]], *, sentence: str, comparison: str, opponent: Tuple[int, int], behavior: bool = True,
                suggestion: str = "") -> Finding:
    """One finding of single kills: a round can come several times, and both under yes and under no."""

    views = {view.ref: view for view in (*yes, *no)}
    return Finding(
        id=f"{name}:{scope.name}", kind=name, topic=topic, scope=scope, sentence=sentence, comparison=comparison,
        count=len(yes), total=len(yes) + len(no), unit="rounds" if name.startswith("first_") else "deaths",
        rounds=tuple(sorted({view.ref for view in yes})), other_rounds=tuple(sorted({view.ref for view in no})),
        maps=len({ref.map_game_id for ref in views}), elsewhere=None, opponent=opponent if opponent[1] else None,
        left_out_rounds=_reasons(left_out), **_checks(views.values()),
        behavior=behavior, suggestion=suggestion or None,
    )


def _checks(views: Iterable[_View]) -> dict[str, int]:
    rows = [view.row for view in views]
    reviewed = sum(row.reviewed for row in rows)
    return {"reviewed": reviewed, "not_reviewed": len(rows) - reviewed,
            "agrees": sum(row.official == "agrees" for row in rows),
            "app_differs": sum(row.official == "app_differs" for row in rows),
            "person_differs": sum(row.official == "person_differs" for row in rows)}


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
    if row.finding.scope != finding.scope:
        return "other_player"
    if _lean(row.finding) * _lean(finding) < 0:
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
            seen: Mapping[RoundRef, HabitRound], fragile: bool) -> Finding:
    finding, direction = row.finding, row.direction if passed else None
    finding = replace(finding, stands_out=direction, fragile=fragile, chance=row.chance if row.smallest < 1 else None)
    size = f"{finding.total} {finding.unit}" if finding.total != 1 else f"1 {finding.unit[:-1]}"
    size += f" on {finding.maps} maps" if finding.maps != 1 else " on 1 map"
    fits = f"The true rate could be {_range_in_ten(finding.count, finding.total)}."
    if direction:
        sureness = f"Unlikely to be luck ({size}). {fits}"
        if fragile:
            sureness += " But one or two misread rounds could undo this."
    elif finding.total < SMALL_SAMPLE:
        sureness = f"Small sample ({size}): this says little yet."
    elif row.not_compared:
        sureness = f"{row.not_compared}, so this was not checked against luck ({size}). {fits}"
    elif finding.chance is None:
        sureness = f"Not checked against luck ({size}). {fits}"
    else:
        sureness = f"Could be luck ({size}). {fits}"
    unchecked = finding.kind in UNCHECKED_KINDS
    reviewed_only = None if unchecked else _reviewed_only(finding, direction, without)
    # A pattern is what stands out. How it is named then follows CONTEXT.md: Rounds and Map Games that show it.
    tell, to_confirm, shown = None, (), finding.pattern_rounds
    denied = reviewed_only in ("flips", "other_player")
    if direction and not finding.behavior and not denied and not unchecked:
        to_confirm = _to_confirm(shown, seen)  # A result is no Tell, and it can rest on misread rounds just the same.
    if direction and finding.behavior:
        confirmed = [ref for ref in shown if seen[ref].reviewed and not unchecked]
        enough = len(confirmed) >= 3 and len({ref.map_game_id for ref in confirmed}) >= 2
        if enough and not denied:
            tell = "confirmed_tell"
        elif len(shown) >= 2:
            tell, to_confirm = "candidate_tell", () if denied or unchecked else _to_confirm(shown, seen)
    label = {"confirmed_tell": "Confirmed Tell", "candidate_tell": "Candidate Tell"}.get(tell or "", "")
    counted = finding.reviewed + finding.not_reviewed
    behind = "the 1 round" if counted == 1 else f"the {counted} rounds"
    checked = [f"A person reviewed {finding.reviewed} of {behind} behind this. {_with_the_record(finding, counted)}"]
    if unchecked:
        checked = ["The app read this about the Spike, and nobody has checked it: a person who confirms a round is not asked about the "
                   "Spike, and the official record was not compared for it."]
    if reviewed_only == "fades" and tell == "confirmed_tell":
        label += ", but it would not stand out from the reviewed rounds alone"
    elif reviewed_only not in (None, "holds"):
        checked.append({
            "flips": "But the reviewed rounds alone point the other way.",
            "other_player": "In the reviewed rounds alone, another player would lead.",
            "fades": "It would not stand out from the reviewed rounds alone.",
            "nothing": "No reviewed round counts for this.",
        }[reviewed_only])
    if tell == "candidate_tell":
        if to_confirm:
            checked.append("The app read rounds behind this that nobody reviewed, so this stays a Candidate Tell until a "
                           f"person confirms {len(to_confirm)} more.")
        elif unchecked:
            checked.append("So this stays a Candidate Tell.")
        elif denied:
            checked.append("So this stays a Candidate Tell until more rounds are reviewed.")
        else:
            checked.append("It is a Candidate Tell: that takes fewer rounds and maps than a Confirmed Tell.")
    elif to_confirm:
        checked.append(f"The app read rounds behind this that nobody reviewed. A person should confirm {len(to_confirm)} more "
                       "before you build on it.")
    kind = next((kind for kind in (*_KINDS, *_PLANT_KINDS) if kind.name == finding.kind), None)
    advice = finding.suggestion
    if finding.kind == "second_half":
        advice = {"often": "Consider that they get stronger after the change of sides, and keep something for it.",
                  "seldom": "Consider that they get weaker after the change of sides, so a poor first half is not the end."
                  }.get(direction or "")
    elif kind:
        advice = kind.often if direction == "often" else kind.seldom
    return replace(finding, sureness=sureness, tell=tell, label=label, to_confirm=to_confirm, reviewed_only=reviewed_only,
                   checked=" ".join(checked), suggestion=(advice or None) if chosen else None)


def _reasons(left_out: Mapping[str, Sequence[RoundRef]]) -> Tuple[Tuple[str, Tuple[RoundRef, ...]], ...]:
    return tuple(sorted(((reason, tuple(sorted(rounds))) for reason, rounds in left_out.items()),
                        key=lambda row: (-len(row[1]), row[0])))


def _with_the_record(finding: Finding, counted: int) -> str:
    if not finding.agrees and not finding.app_differs and not finding.person_differs:
        return "None was fully compared with the official record."
    parts = [f"{finding.agrees} of {counted} agree with the official record."]
    if finding.app_differs:
        parts.append(f"The app read {finding.app_differs} of the {counted} differently.")
    if finding.person_differs:
        parts.append(f"In {finding.person_differs} of the {counted}, a person said something else than the record.")
    if rest := counted - finding.agrees - finding.app_differs - finding.person_differs:
        parts.append(f"{rest} {'was' if rest == 1 else 'were'} not fully compared.")
    return " ".join(parts)


def _sentence(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}." if text else ""


@lru_cache(maxsize=4096)
def _key(name: Optional[str]) -> str:
    return " ".join(name.split()).casefold() if name else ""


def _other(role: str) -> str:
    return OPPONENT if role == TARGET else TARGET


def _other_side(side: str) -> str:
    return "defense" if side == "attack" else "attack"
