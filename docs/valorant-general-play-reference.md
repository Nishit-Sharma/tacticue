# How VALORANT is generally played

A gameplay reference for Tacticue's VOD analyzer and its human reviewers.

Foundation reviewed on **2026-10-14**; full-archive expansion reviewed on **2026-10-15**. Scope is ordinary, standard 5v5 Spike play, with professional Broadcast VOD analysis as the main application. Examples also explain concepts a beginner can use in ranked. Custom settings, console mechanics and alternate modes need their own rules.

Tacticue is the user's chosen project name. The local repository still uses Wayfinder in its README and code. This reference adds domain knowledge without renaming or changing the analyzer. Its terms follow the project's `CONTEXT.md`: Target Team, Opponent, Broadcast VOD, Map Game, Round, Observation, Inference and Recommendation.

## How to use this reference

For a first reading, follow the chapters in order. For a VOD question, start with the relevant gameplay chapter, then use the [annotation guide](#11-annotating-a-vod-without-inventing-context). The [source index](#14-source-index-and-review-status) distinguishes full text, transcript review, sampled visuals and unreviewed leads.

1. [The objective and round phases](#1-the-objective-and-round-phases)
2. [Economy and loadouts](#2-economy-and-loadouts)
3. [Map control and information](#3-map-control-and-information)
4. [Roles and responsibilities](#4-roles-and-responsibilities)
5. [Angle clearing, movement and shooting](#5-angle-clearing-movement-and-shooting)
6. [Spacing, trading and team-fighting](#6-spacing-trading-and-team-fighting)
7. [Utility and timing](#7-utility-and-timing)
8. [Attack, defaults and executions](#8-attack-defaults-and-executions)
9. [Defense, retakes and postplants](#9-defense-retakes-and-postplants)
10. [Team decisions and adaptation](#10-team-decisions-and-adaptation)
11. [VOD signals, uncertainty and worked annotations](#11-annotating-a-vod-without-inventing-context)
12. [Beginner practice with answers](#12-beginner-practice-with-answers)
13. [Stable concepts and versioned examples](#13-stable-concepts-and-versioned-examples)
14. [Sources and review status](#14-source-index-and-review-status)
15. [Gaps and update priorities](#15-gaps-and-update-priorities)

The expanded context has three companions: [team strategy and review](valorant-team-strategy-and-review.md), [utility and map context](valorant-utility-and-map-context.md), and [mechanics, practice and evidence](valorant-mechanics-and-practice.md). The [complete bookmark source ledger](valorant-bookmark-source-ledger.md) accounts for all 782 candidates discovered across the 2,054-post archive. It distinguishes full review, partial review, duplicates, irrelevant material and inaccessible lessons. No video is represented as continuously watched merely because it was downloaded or its captions were read.

A second pass revisited all **633 previously Partial records** by source layer. It recovered missing full caption tracks, author replies, guide bodies, embedded instructions and the public 26-page Haven playbook. Material corrections appear in the companions. The ledger separates complete text reading, sampled visuals, access gates and unavailable speech transcription. Sufficiency for a qualified teaching example does not close the broader full-source reading objective; remaining requirements are explicit per record.

The **11 first-pass Inaccessible records** received a separate recheck. Five previously failed video sources yielded complete caption tracks, a 37-slide Team Liquid Bind deck became readable, and the previously failing DDK media asset was recovered. Those recoveries do not imply full audiovisual review. The ledger records each actual outcome and preserves remaining speech, visual, directory and access limits.

The tactical explanations below are a synthesis. A source link identifies an explanation or example that informed the section; it does not mean that its author endorsed every annotation recommendation. Coaching opinions are useful lenses, not game rules or validated detector targets. All invented scenarios are labeled as illustrative.

## 1. The objective and round phases

Two teams of five play rounds on an Official Map. Attackers try to plant the Spike in a designated site and protect it until it detonates. Defenders try to stop that plant or defuse the planted Spike. Before the plant, eliminating the opposing team can settle the round; defenders also win when the round timer expires without a plant. After a successful plant, eliminating the last attacker does **not** remove the defenders' obligation to defuse. The Spike can still win for a team with no surviving attackers. Killing every defender settles the round for the attackers. These objective states explain why surviving, gaining space and delaying can be more valuable than pursuing another kill. The detailed postplant exception is explicitly corroborated by the community-operated VALORANT Wiki; Riot's beginner page describes the objective but does not spell out that exception. [D1]

Standard regulation play switches sides after 12 rounds and ordinarily ends when a team reaches 13 wins. Competitive overtime and custom settings can alter the ending. Record the actual mode and confirmed outcome rather than applying a score-only shortcut. Riot's beginner guide covers buying, side changes and the objective; its older patch notes document Competitive win-by-two overtime, the ordinary 13-win ending and a custom setting that changes it. Exact overtime resets remain mode- and version-specific. [R1] [R8] [R12]

The project divides a Round into these stages. They describe behavior, not universal clock cutoffs.

| Stage | Beginner explanation | Evidence that helps place it |
| --- | --- | --- |
| Setup | Buy, choose an opening and establish initial positions before barrier drop. | Buy-phase HUD, barriers, loadouts, initial map positions. |
| Opening | Carry out the first contest or initial plan after barrier drop. | First contacts, early utility, lane contests and initial movement. |
| Mid-round | Use new information to probe, hold space or change the plan. | Repositioning, refreshed information, regrouping, changing pressure. |
| Commitment | Invest decisively in a take, hold, stack, retake or other plan. | Entry crossing, coordinated utility and movement, resource expenditure. |
| Resolution | Finish through postplant, retake, save, elimination, defuse or time expiry. | Spike state, surviving players, final movement and confirmed round result. |

A fast rush may pass through Opening and Commitment almost immediately, with little useful Mid-round interval. A failed execute may return to probing before another commitment. Assign stages from the sequence and mark uncertain boundaries. A Rotation is physical movement between areas. A Pivot is a meaningful change of direction or plan. A Reaction is a behavioral change following new information; it is not a separate Round Stage.

Illustrative example: an attacker shoots at B, then moves to A. That proves a movement sequence. It becomes a plausible Pivot if the Spike carrier and several teammates abandon B and assemble for A. The gunfire alone does not establish that the initial plan was B, or that a planned fake became a reaction.

## 2. Economy and loadouts

Credits buy weapons, armor and purchasable ability charges. A player who survives can carry equipment into the next round. Teammates can coordinate purchases and weapon drops. The practical question is what the **team** can afford now, what it expects the Opponent to have, and what the next round will look like after either result. One expensive gun does not make a coordinated full buy.

| Term | What it means | Common tradeoff |
| --- | --- | --- |
| Pistol round | The opening after an economy reset, usually played with limited purchases. | Armor, a stronger sidearm and utility compete for scarce credits. |
| Eco or save purchase | Spend little to strengthen a later buy. | Lower immediate strength, but coordinated future equipment. |
| Light or partial buy | Buy some equipment while protecting a later purchase. | Enough threat for a chosen plan without exhausting the bank. |
| Force buy | Spend despite being unable to afford a preferred full loadout. | Improve the chance to win now at the cost of a weaker next-round buy if this round is lost. |
| Full buy | A coordinated loadout appropriate to the team's plan. | Weapon strength must leave enough useful utility and protection. |
| Bonus round | Retain weapons from preceding wins instead of upgrading everything. | Accept a weapon disadvantage to preserve money or take opposing rifles. |
| Anti-eco | Play against an Opponent expected to have cheaper equipment. | Protect expensive weapons while avoiding predictable, cramped fights. |
| Save during live play | Preserve equipment after abandoning a low-probability round win. | Future value versus the remaining chance to win now. |

These are coaching terms, not discrete labels guaranteed by the HUD. An SMG can be a deliberate close-range weapon, a bonus weapon or an affordability constraint. Distinguish the visible purchase from the inferred buy category. Sliggy's first-person interview highlights pistol, bonus and early buy rounds as useful places to study a team's prepared response to an Opponent. That is a viewing priority, not proof that other rounds lack strategy. [C4]

Economy changes the fight. A team with cheaper weapons may seek short distances, a stack, a surprise timing or a weapon pickup. A team with stronger rifles may prefer distance, trade support and utility to reduce those opportunities. A stronger buy still loses if it feeds isolated fights into favorable shotgun positions. At match point, or when a planned ultimate supplies unusual value, preserving a textbook next buy may matter less than the immediate round.

Saving equipment and spending little in Setup are different decisions. Keeping an expensive weapon can outweigh the chance of a desperate retake. Hunting a saver can damage the Opponent's future economy, but losing the hunter's rifle can damage one's own. The final round of a half changes the value of future equipment.

Riot's Patch 1.11 introduced reduced round credits for certain surviving players on the losing side. Consequently, "survive and collect ordinary loss income" is an unsafe assumption. The source is historical provenance, not a complete current economy specification. For exact arithmetic, use a mode- and patch-bound ruleset plus the buy HUD's credits and next-round projection. [R8]

Current example: Patch 13.06 explicitly introduced Warden in the 2,900-credit rifle tier alongside Vandal and Phantom. A table that lists those two as the only weapons in that tier is already stale. Patch 9.10 introduced Regen Shield as a different armor option, so shield state should not be reduced to one undifferentiated number. Read the named item and relevant HUD state. [R3] [R6]

For VOD review, record each visible weapon, armor state, credit total and available utility before assigning a buy label. Recover pickups and drops across rounds. If the broadcast hides credits, report a visible rifle/SMG distribution and leave affordability unknown. A loadout is evidence; "they forced because they were desperate" is an unsupported motive.

## 3. Map control and information

### Control means usable space

Map control is the ability to occupy or contest an area, move through it, or deny the Opponent useful access. A player standing in an area does not necessarily control it. They may be exposed, unable to hold the next angle or disconnected from help. Control is stronger when the team can use the space, cover its entrances and respond if it is contested.

Space matters because it creates routes, reduces the places opponents can safely hide and limits how they can rotate. Mid control may open a second entry route to a site. Deep defensive control may reveal a quiet lane and free a player elsewhere. Giving ground can preserve a life and produce a better retake; holding ground can prevent a squeeze or save time. The value of the same area changes with the Spike, clock, numbers, weapon ranges and utility.

A choke is a narrow passage that funnels players. A split attack reaches a site through different approaches. A pinch pressures a position from converging directions. Taking another route can make defenders divide their attention, but it also divides attackers and creates a coordination problem. More occupied space is not automatically better if nobody can support the decisive fight.

Bacon9's Split article gives a map-specific illustration. His narrative connects defensive mid control with how many routes the team must cover, then traces attempts to challenge or preserve that control with different utility. The four reviewed diagrams show different wall and orb placements. They illustrate a changing tactical problem; they do not establish universally correct Split setups or measured rotation times. [B2]

### Information has a source and an age

Positive information is a sighting, a confirmed reveal, a triggered device or another corroborated sign of a player. Negative information is evidence that an area was checked and nothing was detected. Negative information applies only to the checked area and moment. A recon with no detection does not prove that a whole site is empty. Cover, utility destruction, timing and ability-specific detection rules can leave gaps.

Separate the following states in notes: seen now, last seen at a stated time, reported by a teammate, inferred from a sound or utility use, and unknown. A sound or ability identifies pressure, not necessarily the number of players or the Spike. Several abilities can simulate a stronger commitment than the team actually makes. Fake pressure is useful because defenders must make decisions before certainty arrives.

Information becomes stale when an unchecked route permits movement. If an attacker checked a corner, looked away and nobody held its entrance, the corner may need clearing again. Conversely, a fresh recon plus teammates covering entrances may justify faster movement. There is no universal number of seconds after which every piece of information expires.

TDAWGG's reviewed peeking explanation links movement to what the player anticipates about possible opponents and angles. His custom-map demonstration contrasts a small information check with a broad exposed walk. The useful principle is to choose the check for the remaining uncertainty, with an escape route and a plan for what the information changes. His claims about nearly risk-free map spots are conditional coaching claims, not guarantees. [C3] at 1:11-3:50 and 5:35-7:19

For Tacticue, record the footprint as a Pressure Signal: revealed players, utility, gunfire, footsteps, locations and timing. Commentary and crowd volume do not substitute for game evidence. An observer's all-player minimap and outlines reveal more than the Target Team could know. Preserve that distinction throughout analysis.

## 4. Roles and responsibilities

Agent class describes a toolkit. Tactical responsibility describes what a player is doing in this round. They are related, but not interchangeable. Riot groups agents into Duelists, Initiators, Controllers and Sentinels. The general purpose is to combine their tools to solve a team problem. The beginner page's old agent and map counts are not current roster facts. [R1]

| Class or responsibility | Beginner explanation | Useful VOD question |
| --- | --- | --- |
| Duelist | Often supplies a way to contest a duel or break into dangerous space. | What enabled the first engagement, and could others follow? |
| Initiator | Often gathers information or disrupts defenders so teammates can act. | Did the team act while the useful effect existed? |
| Controller | Restricts sightlines and shapes which fights remain available. | Which threat was blocked, and what route or angle remained? |
| Sentinel | Often protects territory, gathers local information or punishes entry. | What did the setup actually detect or delay, and was it active? |
| Entry | First player crossing into a contested area. | Which zone did they create access to? A death can still enable the take. |
| Trader or second player | Follows with the ability to contest the first player's opponent. | Was the follow-up physically possible at the contact? |
| Support | Uses utility or covers another player during an action. | What did the support enable, and did casting or positioning reduce gun readiness? |
| Lurker | Applies separated pressure or watches a route to exploit movement. | Was that separation creating information or a usable timing? |
| Anchor | Holds or delays at an area while teammates operate elsewhere. | Can they survive, delay or communicate enough for help? |
| Rotator | Can reinforce areas based on the round's developing evidence. | What space and information allow that flexibility? |
| Spike carrier | Carries the objective, then may become the planter. | Is the Spike safe and close enough to the intended commitment? |

A Sentinel can take the opening fight, a Duelist can hold a flank, and a Controller can entry after the original entry dies. Assign the observable responsibility at the timestamp. A player's agent selection does not prove an internal team assignment.

Composition creates capabilities and missing capabilities. Without passive flank coverage, players may need to hold routes themselves or manage tighter timing. Without long-lasting sightline control, a team may need a faster take or different routes. Double Duelist can create repeated fast threats while leaving fewer resources for other jobs. It is neither inherently wrong nor universally superior.

Elevated's reviewed article argues that compositions adapt to the problems opponents pose, including different ways Sentinels can contest fast attacks. Treat this as his strategic interpretation. This reference does not reproduce his pick-rate, trophy or chronology claims as validated statistics. His broader warning about declaring a game "solved" is useful when reviewing a new composition from a small sample. [B3]

## 5. Angle clearing, movement and shooting

### Choose the exposure before taking the duel

An angle is a line of sight an opponent might use. Clearing means checking likely positions with the crosshair, information or utility before passing them. Slice the view into manageable threats where the geometry permits it. If a movement exposes several unknown positions at once, the player must react to several possible locations while opponents can already hold the entry.

Walking can preserve surprise by reducing movement sound, at the cost of travel time. Running can reach a useful timing or exploit a short utility window, while creating audible pressure. The right choice depends on whether surprise or arrival time matters more. Sound depends on the movement, distance, geometry and effects. Recorded footsteps do not prove that a particular opponent heard them, especially when the audio is from a spectator or another player's POV. Riot's beginner page introduces this walk-versus-run choice. [R1]

Keep the crosshair at a plausible target height and position before exposure. Account for elevation, crouched targets, cover and the width of the expected swing. "Always head height" is useful beginner shorthand, but map height and target posture change what head height means. Check whether the player had a reason to aim at another threat before calling placement wrong.

| Approach | What it tries to achieve | Why it can fail |
| --- | --- | --- |
| Small jiggle or shoulder exposure | Obtain a glimpse, a shot or an audio reaction while limiting exposure. | Repetition becomes predictable; penetration or a pre-aimed shot can punish it. |
| Jump spot | Briefly reveal a view, then return to cover. | The jump can be audible or too wide; a penetrable escape position remains vulnerable. |
| Deliberate fight peek | Expose an anticipated threat with the weapon ready. | The expected threat may be wrong or accompanied by another angle. |
| Wide swing | Move past a holder's expected crosshair position or create room for a teammate. | It commits more space and may expose several additional threats. |
| Utility-assisted clear | Reduce uncertainty or impair a threat before crossing. | The effect may miss, be destroyed, expire or leave an unchecked pocket. |

Distance from the corner changes which parts of a model become visible and how much angular motion a peek creates. That geometric relationship is distinct from network peeker's advantage. It does not mean that the player farther from a corner always wins. Weapon readiness, surprise, timing, utility and extra exposed angles still matter. TDAWGG discusses wall distance and breaking down angles; Riot's older technical explanation identifies latency and animation as reasons a screen view may not match the underlying firing state. The old article's numerical latency estimates are not current universal constants. [C3] at 6:49-7:19 [R10]

### Move between accurate shots

For an ordinary rifle fight, stopping before the accurate shot is a sound starting point. Movement error, firing error, recoil and recovery all affect where later bullets go. A player can move between shots or bursts to make the return shot harder, then regain sufficient accuracy before firing again. This is different from assuming that firing throughout a strafe will remain accurate.

Movement error is extra inaccuracy associated with moving. Firing error is inaccuracy that accumulates as shots are fired. Recoil is the weapon's kick during firing. Recovery is the time needed for the weapon's firing state to return toward its resting accuracy. Tagging is the movement slowdown caused by being hit, subject to the weapon and effect rules. These effects can overlap; a later miss cannot be assigned to only one from a muzzle flash or a single rendered frame.

Trick's movement video demonstrates repositioning between shots and reviews Less footage. Use it to understand the movement-shooting rhythm, not as a demand to strafe after every bullet. At close range, continuing a controlled spray may be appropriate. At longer range, shorter bursts or taps may improve control. Committing to a crouched spray can stabilize a fight but reduce escape options. Tagging, cover, ammunition and the immediate threat affect the choice. Weapon- and ability-specific exceptions need their own mechanics. [C2] at 0:32-2:10

Counter-strafing is an opposite-direction input used to change or stop movement. Do not prescribe a fixed Counter-Strike input sequence as a universal VALORANT requirement. The analysis question is whether the shot was sufficiently accurate for the situation. Keyboard inputs and exact velocity usually are not visible in a Broadcast VOD. A static-looking background or opponent animation alone does not prove the firing state.

Riot's Patch 11.08 explicitly sought a more situational balance between tapping, bursting and spraying and changed rifle recoil behavior. Old videos remain useful for concepts, while their exact recoil patterns and optimal sequences need patch checks. [R5]

For a suspected missed shot, look at surrounding frames and HUD evidence. Riot's hit-registration explanation distinguishes server results from delayed tracer and hit-effect presentation. A tracer frame alone cannot prove an intended headshot, a hit-registration bug or cheating. Record the visible crosshair, firing sequence, damage evidence and recording limitations separately. [R9]

## 6. Spacing, trading and team-fighting

A trade kill is a return kill on the opponent who has just killed a teammate. A trade opportunity or setup gives the next player a usable return threat. A well-supported follow-up can miss and still have been a reasonable opportunity; it is not then a completed trade kill. A team can lose a player and still gain a useful exchange, space or the plant. Evaluate what the action enabled, not only the first death.

Spacing has two competing demands. Players need to be close enough in route and timing to support the same fight, but separated enough to avoid one spray, flash or damage ability disabling them together. Distance in meters is a weak substitute for this question: **Can the next player threaten the same opponent before that opponent safely resets?** A wall, smoke, doorway, elevation, weapon equip, reload or different target can make nearby teammates unable to trade.

There is no universal trade window. A close doorway duel differs from a long-range sniper duel or a dash entry. A detector should record observed time to follow-up, visibility and geometry. It should reserve "missed trade opportunity" for a review that establishes the opportunity. No return kill does not automatically prove poor spacing, hesitation or baiting.

Bacon9 proposes a useful lens for team-fighting: where the team fights, how it enables the fight, and when players act. He separates proactive or progressive fights from receiving fights. These describe behavior rather than attacker and defender sides. Defenders can proactively push; attackers can receive a retake in a postplant. This is the author's framework, not an exhaustive scientific model of every fight. [B1]

For a coordinated action, state the zone more precisely than "take B." Players may clear the close pocket together, take a lane, or force one side of a defender's cover. Support should match that zone. One teammate aiming left while the other commits right may be a coverage plan or an unsupported split; the remaining threats and comms determine which.

A first player can draw a holder's crosshair with a jump, wide swing or mobility ability while a teammate takes the more favorable shot. That can work when the next player is ready and threatens the same holder. It can fail if the holder resets, the route exposes a second opponent or the entry gets isolated. Sacrificing one's life without a usable follow-up is not inherently good teamwork.

A crossfire places threats at different positions against a shared approach. It makes the entrant divide attention. Smokes, flashes, terrain and sequential clearing can break the setup. It never guarantees that both holders cannot die. A contact-and-hide setup, called "tiki taka" in Bacon9's article, alternates pressure as one holder withdraws and another engages. Receiving fights still need a trigger, timing and defined fallback positions. [B1]

Reviewed visual example: in the article's short A Root clip, one PRX player crosses first while others remain near the doorway. Another short clip shows Jinggg crossing into view before the following players. These samples illustrate why crossing order and the trader's sightline matter. They do not expose team comms or prove an intentional failure to support. The article's complete PRX-T1 Map Games were not independently reviewed for this reference.

## 7. Utility and timing

The expanded [utility companion](valorant-utility-and-map-context.md) separates cast, landing, activation and teammate conversion; it also develops sensor footprints, changed trip placements, remote body-position costs and recovery choices.

Utility is the collection of abilities that changes a fight or the objective situation. A smoke changes sightlines. A flash or nearsight limits vision. A reveal supplies bounded information. A damage or displacement ability threatens a position. A slowing or trapping tool can delay or isolate. Mobility can change contact timing. Healing and protection can affect which risk a player can take. Classifying the function in the current situation is more useful than simply counting casts.

| Function | What a team may gain | Evidence required for that conclusion |
| --- | --- | --- |
| Information | Narrow the set of possible threats. | The checked area, detected identities and timing; coverage gaps remain explicit. |
| Isolation | Remove a sightline while fighting another threat. | Placement, actual blocked view and the remaining angles. |
| Disruption | Make an opponent turn, move, stop holding or spend a resource. | A visible reaction or qualified inference; an emitted effect alone is insufficient. |
| Delay | Keep opponents from crossing or interacting with the objective. | Crossing/interaction behavior during the effect, not the nominal duration alone. |
| Entry support | Create an opportunity to cross and contest space. | Teammate movement aligned with the effect and a usable route. |
| Objective support | Protect a plant, deny a defuse or create a retake window. | Spike state, interaction evidence, location and remaining time. |

The useful window is when the effect reaches the relevant threat, not necessarily when the button is pressed. A flash thrown before teammates are ready can expire without a follow-up. A smoke placed late can leave the entry exposed. A recon landing alongside pressure can force the holder to choose between destroying it and fighting the entry. Layering utility can create overlapping problems, but spending everything at once can leave the team with nothing for the next line or postplant.

Trick's reviewed utility video explains why a copied lineup should fit the team's route, position and timing. He contrasts a distant lineup with staying close enough to support the take, and shows how the same recon can pursue different purposes. A dart destroyed without scanning anyone can still draw aim or enable a flash. That is a plausible utility contribution when the sequence supports it; "zero scans means zero value" is a poor detector rule. His diagram's claimed fully cleared zones still need the actual ability's coverage and opposing positions verified. [C1] at 0:20-1:41 and 4:49-7:12

Low-player-count situations change the cost of putting the weapon away. In a 3v3, another live gun near the contact may matter more than returning to a distant lineup position. Conversely, a protected utility cast that removes a dangerous angle can be worth the delay. Trick's 3v3 example highlights this tradeoff; it does not establish that utility is generally wrong whenever only three players remain. [C1] at 1:41-2:18

Preserving utility is also situational. An anchor may hold a second delaying tool for the actual crossing rather than the first sound. A player facing certain death may gain more from using it immediately. An ultimate can create a round plan, force the Opponent to withdraw, or bait a costly response. A round lost with unused utility is a review question, not proof that any earlier cast would have saved it.

For a VOD annotation, separate Ability State, Ability Use and observed effect. An icon changing does not establish where an ability landed or whom it affected. Keep identity stable across HUD changes. Riot's Patch 9.10 delayed utility statistics in the combat report until round resolution, which matters when interpreting when feedback was available to a player. [R6]

## 8. Attack, defaults and executions

### A default creates choices

A default is a repeatable opening arrangement for gathering information, contesting useful space and preserving options. Players may spread across lanes, pair up for a specific fight or retain a larger group. The distribution depends on what opponents can threaten and what the composition can support. A default is not synonymous with five people waiting separately or following a fixed 1-3-1 arrangement.

Each part should have a job: guard against a push, challenge a lane, collect an orb, hold a route, draw utility or establish a position for a later split. The team then needs a way to turn that information and space into a commitment. Passive waiting can fail if the clock disappears, isolated players are picked off or the Opponent gains control of the route the eventual hit needs.

A contact play approaches quietly with weapons ready and commits when contact or another trigger occurs. A fast execute invests utility and movement early to overwhelm a setup or exploit a known weakness. Both can be good. A quiet approach may preserve surprise but lose time; a fast take may arrive before rotations but into unscouted utility. Repeating one pace makes the Opponent's preparation easier.

Trick's strategy-board video uses a 1-3-1 mid default as an example of building utility around positions the team already reaches. The general lesson is to make the utility serve the plan. The number and named map routes are examples, not universal default requirements. [C1] at 3:27-4:49

Sero's full reviewed defaulting transcript distinguishes actively taking space with a group from holding against an expected push. A lone player can protect the weaker lane while a group contests another. His explanation also covers conditioning: repeated pressure can create an expectation that a later route change exploits. Opponents can recognize and adapt to that repetition too. His claims that every one-for-one favors attackers, the Spike should always be left back during defaults and all smoke support is global are too broad. Losing the Spike carrier, key utility, space or time can make a trade costly; support range depends on the agent and ability. [C5] at 0:29-0:55, 3:07-6:19, 6:21-7:32 and 7:33-8:12

An older bookmarked public Haven playbook, shared by Elevated in 2024, makes those branches concrete. Its A-main pressure can lead to continuing the take, holding for a reaction, moving elsewhere, or repeating familiar utility before contesting Garage. The written plan has several possible endings. Treat it as a historical example of creating options, with neither a guaranteed defensive reaction nor a mandate to execute immediately after any opening kill. Its author is not independently established and the strategy diagrams were unavailable for visual verification. [B4]

### An execute solves a sequence of threats

An execute is a coordinated site take. Decide which route and zone the entry will contest, which sightlines to block, what to clear, who follows, where the Spike goes and how the team will hold afterward. The utility and players need to reach the threats at compatible times. The Spike carrier must be able to arrive and plant safely enough for the round's remaining time.

A simple illustrative plan is to block the long supporting sightline, clear the close corner, cross together, then protect the planter. If a recon reveals two defenders in the intended zone, the team may use a second layer, attack the weaker route or stop the commitment. That response depends on time and the Spike's safety. It is not always feasible to rotate after the entry crosses.

Splitting through two approaches can make defenders turn between threats. If one group arrives much earlier, it may fight alone and die before the other becomes relevant. A lurker can pin a defender, catch a rotation or keep an exit safe. They can also leave the main take without enough bodies. Ask whether the separated player had a useful relationship to the team's commitment.

A fake creates pressure in one area to influence the Opponent while the real objective goes elsewhere. The pressure must be credible enough to affect decisions, and the real take still needs time and resources. One smoke followed by a move is evidence of pressure and movement. It is insufficient to prove a deliberate fake or that the Opponent believed it.

### Rotations cost information as well as time

Before rotating, weigh the new evidence against the cost of leaving acquired space. Is the destination actually weaker? Are transit routes safe? Can the Spike arrive? Can a lurker preserve the original threat? Has the Opponent seen the departure? A late rotation may run into a stack, a flank or insufficient plant time. Continuing into a known prepared defense can also be worse.

Bacon9's Split example follows an adaptation chain: a defensive control pattern, an attacking challenge, a revised defense, then an attacking utility response. This is a useful pattern for reviewing counterplay. Label the sequence the footage supports, and retain the author's interpretation separately. Team intent, the historical origin of a setup and universal superiority do not follow from a wall placement alone. [B2]

## 9. Defense, retakes and postplants

### Defend access, then decide where to fight

Defense wins by protecting the objective and surviving long enough to deny the plant or defuse. A setup can combine information, stalling utility and players who support one another. Some rounds contest early space; others receive an attack from safer positions. A good defense can give up a site deliberately for a coordinated retake. A passive setup can still fail if it gives away every useful retake route.

An early defensive fight can gain information or deny a valuable lane. It also risks losing a player before the team knows where the Spike will go. Aggression is easier to justify when supported, bounded by an escape plan, or needed to avoid being squeezed. In a numbers advantage, reducing isolated risk often helps. But sitting still while the Opponent takes every route can turn that advantage into several unsupported duels.

An anchor chooses how long to contest, which tool to use and where to fall back. A rotator needs enough information to reinforce the right area. A hard stack concentrates bodies, accepting weakness elsewhere. A gamble stack is a choice made with limited confirmation; stronger evidence may make a stack a reasoned response. Record the evidence available when the choice occurred.

Defensive rotations should respond to the strength and freshness of the Pressure Signal. Seen Spike and sustained player movement are stronger evidence than one early smoke. Quiet-lane information can permit reinforcements. Fully abandoning an unconfirmed lane can invite a fake. Sending one flexible reinforcement may be a better compromise than moving everyone, provided that player has a useful route.

Bacon9's distinction between receiving and progressive fights applies here. Even a receiving crossfire needs a shared contact area, an activation trigger and a fallback. Utility that separates the holders can dissolve the setup. Judge the behavior the setup produced instead of assuming that its diagram guarantees success. [B1]

### A retake needs a route and a defuse opportunity

A retake is the attempt to regain a planted site. Defenders need to contest or avoid the relevant threats, reach the Spike and finish the defuse before detonation. Killing opponents helps, but the objective clock remains decisive. If there is no credible route or insufficient time to complete the interaction, preserving equipment may be the more useful decision.

Waiting briefly for teammates can improve trade support and allow multiple approaches. Waiting too long can make the objective impossible. A flank can create an important crossfire, but the flanker arriving after the Spike detonates has not contributed a usable retake threat. Utility saved for the defuse can be worth more than an extra early duel. Utility used to clear an urgent unknown angle can also be necessary to reach that point.

Tapping the Spike can provoke a swing or force objective-denial utility. A defender may then stop the interaction, fight or continue while protected. The sound of a tap is not proof of a completed defuse or a commitment to hold it. Without a visible progress indicator, treat the checkpoint and remaining interaction time as unknown. Smoke can conceal the interaction while leaving a predictable spam target.

Riot/VCT's DECODED lesson with ShahZaM supplies a reviewed historical retake example. One defender initially reinforces without the whole team rotating on incomplete information. Later, the site players concede an unfavorable local fight, regroup, use information and sightline isolation, and contest together. The lesson is to preserve a feasible coordinated action. It does not establish that every site should be conceded, or directly teach when to save equipment. Concession gives attackers a plant and postplant positions; contesting can be better when help is ready or the attacking clock is low. The old Astra/Sova/Phoenix details need patch checks. [C6] at 2:32-3:34 and 4:38-6:30

The Haven playbook also includes a planned A retake conditioned on a strong site read and available Lockdown. That is a conditional resource plan, not evidence that any anchor leaving A intended this setup. Its exact utility coverage was not verified. [B4]

### A postplant changes the attacker's job

After planting, attackers defend the planted objective. They may play on site, fall back to a line of sight on the Spike, hold a crossfire or threaten the defuse with utility. The plant position changes what cover and routes can support that plan. A safe plant can be difficult to defend after withdrawal; an open plant can be easy to contest afterward but risky to complete.

Give surviving players complementary jobs. One may watch a retake lane while another watches the Spike. If everyone chases kills or leaves the Spike unseen, the retake can become easier. If everyone hides too far away, smokes and a protected defuse can cut them off. A lineup player needs the effect to reach the Spike at a useful time and still needs the rest of the plan to survive.

Playing time can mean avoiding unnecessary exposure, but it can also mean fighting to prevent a safe defuse. A peek can be appropriate when defenders are about to finish, when it coordinates with a teammate, or when it denies their usable route. "Never peek in a postplant" is a bad universal rule.

Current map example: Riot changed Corrode's defender paths and A plant zone in Patch 13.08 specifically to affect rotations, retakes and postplant play. A plant-to-cover relationship measured on older Corrode footage cannot simply be applied to the new geometry. [R2]

## 10. Team decisions and adaptation

The expanded [team companion](valorant-team-strategy-and-review.md) develops staged entries, credible fakes, resets, retreat branches and connected rotations. Composition matchup cycles remain contested coaching theory: one [Rocket post](https://x.com/RocketBullets/status/1967748817651916837) and its older quoted explanation disagree about slow play versus scripts. Treat such labels as hypotheses to test against the actual map, resources and responses.

A practical decision process begins with the objective, time, remaining players and the information they actually have. Then compare the available routes, weapons and utility. Choose an action that changes the current problem, with a trigger and a fallback if the first assumption fails.

For example, an illustrative 4v3 attacker advantage is valuable, but not sufficient to call every fight wrong. Four attackers may be confined to one area with a flanker approaching. Coordinating to clear one side can restore useful space. Four attackers with safe space, a protected Spike and fresh information may instead gain more by avoiding isolated re-peeks.

Useful calls communicate facts and actions: "Two seen here, Spike not seen," "I can flash when you're ready," "Hold this crossing while I move," or "Plant safe; we can still see the Spike from here." Add a readiness response for a synchronized action. These are illustrative call templates. A Broadcast VOD without team comms cannot establish whether they occurred.

Bacon9 describes different teams' swing calls to illustrate timing coordination. The exact wording is team-specific and its use in the cited PRX footage is inferred by the author. The transferable idea is mutual readiness before a shared exposure. A synchronized-looking action is evidence of compatible timing, not proof of a particular call. [B1]

Adaptation is a response to a recurring problem. If the Opponent repeatedly pushes a default lane, the team might pair players there, change early utility or exploit the space the push abandons. Each answer has a cost. A stronger anti-push group can leave another lane unobserved. An early utility investment can reduce later execute resources. Slowing the pace can avoid an opening trap while allowing a defensive information cycle.

Assess decisions with the information available **before** the outcome. A sound choice can lose to a difficult shot. A weak choice can succeed because the Opponent misses. A later observer view of an unseen enemy does not retroactively make that position known to the player. Preserve the action, its apparent alternatives, its result and the uncertainty as separate parts of the review.

## 11. Annotating a VOD without inventing context

### Start with the source and timeline

Confirm Series, Map Game, Round, Target Team, side, score, game clock and Spike state before assigning a tactical event. Keep the Broadcast VOD timestamp separate from the game clock. Observer cuts, replay inserts, coaching pauses and edited montages can reorder or repeat events. The coaching videos reviewed here contain diagrams, pauses, edited examples or scrubbing; their video elapsed time is a navigation reference, not an official gameplay clock.

Source type changes what can be known.

| Source | Usually available | Important limits |
| --- | --- | --- |
| One player's original POV | Their rendered view, local HUD, recorded game audio and any captured comms. | Offscreen teammates and enemies, exact inputs, unrecorded comms and intent. |
| Broadcast observer view | Selected POVs, spectator minimap/outlines, scoreboard and some team states. | Observer choices hide events; spectator knowledge exceeds player knowledge; casters infer motives. |
| In-game replay recording | Potentially several POVs and observer views. | Reconstruction, playback speed and visibility settings affect what is shown. |
| Edited coaching clip | Selected moments plus a coach's explanation or diagrams. | Pauses, omissions, annotations and replayed actions cannot define the original timeline. |

Riot's Replay overview lists controls for all-player POVs, outlines, speed, HUD and minimap. Its documented limitations include an omniscient minimap even with enemy outlines off and missing ability-placement interfaces. That source is a launch-era description; confirm fixes or later behavior for the replay version under review. More perspectives help establish positions, but do not automatically recover comms or intent. [R11]

### Keep four layers separate

| Layer | Example | Evidence standard |
| --- | --- | --- |
| Observation | "The first player crossed while the follower's weapon was still equipping." | Timestamped visible sequence with stable identities. |
| Inference | "The follower was unlikely to contest this holder before the first player died." | Geometry, equip sequence and contact timing; uncertainty stated. |
| Recommendation | "Review a shared ready cue or a later first crossing." | An actionable alternative conditional on the established problem. |
| Ground Truth | A reviewer accepts a source-bound annotation for evaluation. | Human review and the project's acceptance process; source popularity is insufficient. |

Use confidence per claim. High means direct, legible evidence with corroborated identity and timeline. Medium means supporting evidence with an important missing element. Low means several plausible interpretations remain. Unknown means the source cannot answer. These are editorial categories, not calibrated probabilities. An Observation can be High while its associated Inference is Low.

### Signals and the context they require

| Topic | Visible signal worth annotating | Required context | What one POV cannot settle |
| --- | --- | --- | --- |
| Round phase | Barrier drop, initial contact, regroup, site crossing, plant. | Confirmed live Round and objective timeline. | An internal plan change from movement alone. |
| Economy | Credits, weapon/armor HUD, drops, carried weapons. | Team purchases, previous survivors, mode/patch and next-round projection. | A team buy plan or hidden affordability. |
| Map control | Occupation, held entrances, clearance and path changes. | Known geometry, unchecked routes, utility and supporting players. | All enemy positions or durable ownership of unseen space. |
| Information | Sighting, reveal, device trigger, footsteps. | Source, coverage, age and who could receive it. | Whether a teammate communicated the information. |
| Roles | First crossing, supporting cast, flank hold, delayed route. | Actual action and relationship to the team plan. | Permanent role assignment or intent from agent class. |
| Spacing/trading | Crossing order, follow-up exposure, blocked sightline, return fire. | Contact angle, readiness, holder position and temporal continuity. | Baiting motive or an available trade from distance alone. |
| Utility | Cast, impact, icon change, visible turn or displacement. | Named ability, patch rules, recipient POV and teammate timing. | Full blindness, scan coverage or value from the cast alone. |
| Default/execute | Lane distribution, repeat opening, grouped crossing and layered casts. | Spike route, prior rounds, meaningful pressure and commitment. | A scripted default, fake or called execute from one player. |
| Rotation/Pivot | Movement, abandonment of space, regrouping elsewhere. | Trigger evidence, remaining routes, time and Spike. | Why the team moved or whether it was planned beforehand. |
| Defense | Early contest, fallback, stack, anchor delay. | Threat strength, inactive utility, team support and retake route. | An unjustified gamble without the team's information. |
| Retake/postplant | Interaction, route timing, plant location, held Spike angle. | Time since plant, visible progress, remaining threats and utility. | Defuse completion from a tap sound alone. |
| Angle clearing | Crosshair sweep, passed pocket, re-clear, broad exposure. | Fresh prior information, map height and available time. | A forgotten corner when a teammate may have covered it. |
| Movement/shooting | Shot cadence, viewpoint displacement, crouch, reload. | Original POV quality, weapon, effect state and surrounding frames. | Exact velocity, keyboard inputs, server shot state or cheating. |
| Team decision | Coherent follow-up, changed pressure, resource reallocation. | The team's known state before acting and repeated evidence. | Comms, intended risk, confidence or the IGL's thought process. |

### Worked annotations

All examples in this subsection are invented teaching scenarios, not findings about a real team or training labels.

**A. A possible trade failure.** Continuous footage shows the follower with an ability equipped from Broadcast VOD 18:21.8 through 18:22.5. At 18:22.1, the first player crosses a doorway and dies. At 18:23.0, the follower equips their rifle and crosses. Observation confidence is High if identity and live continuity are clear. "Follow-up readiness lagged the first crossing" has Medium confidence. A smoke or a second opponent may still have blocked an immediate trade. Ask to review the approach and readiness cue; do not label the follower a baiter. Concepts from [B1] and [C1].

**B. A recon with no scans.** A recon lands, the visible defender turns to shoot it, then a flash arrives while attackers cross. High-confidence Observations are the recon, visible turn, flash and crossing. The recon created competing demands is a Medium-confidence Inference. Whether the defender was fully blinded remains unknown without feedback or their POV. "Failed recon" based solely on scan count would erase its possible contribution. Concept from [C1] at 4:49-5:44.

**C. A rotation after pressure.** A defender leaves A after a B smoke and gunfire. Confidence in the observed temporal order is High. Whether B pressure caused the departure remains Low or Unknown without corroborating context or comms. The actual Spike is only later shown at A. Review whether the initial signal justified that reinforcement using the defender's information at the time. The later Spike location cannot prove the earlier decision was irrational. It may support an Opponent fake hypothesis across several corroborated rounds.

**D. Stale clearance.** A player checks a corner at 0:55 on the game clock, then teammates abandon the route into it. At 0:40, the player crosses without another check and dies to someone in that corner. High-confidence Observations include the initial check, route abandonment, crossing and contact if visible. "The corner could be repopulated" is Medium or High depending on verified routes. Intent and any fresh teammate call remain unknown. Recommend reviewing re-clear responsibility rather than declaring the player forgot a known enemy.

**E. A delayed retake.** Two defenders wait for a flanker, then begin their site entry after a visible late Spike state. Record their positions, entry and defuse progress. "Waiting reduced the remaining defuse opportunity" can have High confidence when the timing is established. "They should always have rushed earlier" is too broad. The earlier route may have been blocked; saving might have been the better alternative. Do not compute exact remaining time from accelerated replay playback.

**F. A numbers advantage with a squeeze.** Four attackers face three defenders, but a fresh reveal shows a flanker approaching while two exit routes are denied. Two attackers contest the open route together. The push is an Observation; "trying to avoid confinement" is an Inference. The recommendation is to review coordinated space recovery, not to penalize any push made while ahead. Record whether the reveal was available to the attackers before they acted.

**G. An apparent movement error.** The broadcast shows an Opponent's model appearing to run as that Opponent gets a kill. Keep the animation and kill as Observations. Moving while firing accurately, exact counter-strafe timing and a server-side error are unknown from this evidence. Obtain the original shooter POV, relevant diagnostics or authoritative feedback before escalating the claim. Riot's technical articles explain why rendered cues can mislead. [R9] [R10]

**H. A separated lurker.** Four attackers take a site while the fifth holds another lane. That distribution is visible. If the fifth catches a reinforcement before it reaches the retake, there is direct evidence of a relevant contribution. If the player never sees anyone, value may still come from holding a route, but that needs team context. A low kill count cannot distinguish a useful lurk from an unhelpful separation.

**I. A saved weapon.** A defender leaves the planted site with a rifle and survives. Annotate the route, weapon and survival. "Save" is a plausible Inference if they cease contesting the objective. Whether it was optimal needs remaining time, health, teammates, bank, next-round plan and score. A clip beginning after withdrawal may hide the reason a retake became unrealistic.

**J. A postplant peek.** An attacker swings after a visible defuse interaction begins, while a teammate pressures another angle. The swing and interaction have High-confidence support. It may be an objective-denial action with Medium confidence. The fact that the player dies does not prove an unnecessary peek. Review remaining time, progress, angle support and the alternative way to stop the defuse.

### A practical note template

```text
Source: Broadcast VOD URL or project evidence reference
Timeline: Series / Map Game / Round; live or replay; VOD interval; game clock
Context: Target Team, side, Official Map version, Patch Window, mode, roster
State: surviving players; Spike; visible weapons/armor/utility; unknown fields
Information: what each relevant player could know, source and age
Observation: one supported action or sequence, with identities and evidence
Inference: interpretation, confidence, supporting context and alternatives
Recommendation: one conditional action a reviewer or team can assess
Limits: unseen areas, missing POVs/comms, cuts, unclear HUD, playback changes
Review: author/date/status; Ground Truth only after accepted human review
```

This is a documentation template, not a claim that the current analyzer has these fields or detectors. Link an annotation to its actual frames or clips before accepting it. This reference supplies no private recording annotations and no new Ground Truth package.

### Repeated patterns require denominators

The project's current convention calls a repeated pattern a Candidate Tell after at least two Observations, and a Confirmed Tell after at least three Rounds across at least two Map Games. Those are project labels, not statistical guarantees. Count unique official rounds, not replay appearances. Report the denominator, Meta Window, side, composition, buy conditions, exceptions and contradictory examples.

Prefer "in 4 of 7 reviewed defensive full-buy openings in this Meta Window" to "they always push." Seven arbitrary rounds without the situation in question are not seven valid opportunities. A small sample can suggest counterplay for review, but should not produce precise success probabilities or causal certainty. Keep footage quality and missing rounds visible in the report.

## 12. Beginner practice with answers

For a deeper practice loop and error taxonomy, see [mechanics and practice](valorant-mechanics-and-practice.md). That companion separates observable crosshair/movement patterns from physical or mental causes, and statistical round summaries from causal explanations.

Try answering each question before reading its answer. These are practice scenarios created for this reference.

1. A recon detects nobody. What else could make it useful?
2. Two teammates are close on the minimap, but the first dies without a trade. What must you check?
3. The last attacker dies after planting. What is the defender's remaining task?
4. A four-player attacking group waits while one player lurks. What distinguishes a useful default from waiting without a plan?
5. A team ahead in numbers pushes a lane and loses the round. Is the push necessarily a mistake?
6. A postplant player uses no remaining utility before dying. Is unused utility enough to prove an error?

### Answers

1. It may draw aim, make a defender move or destroy it, combine with a flash, or establish bounded negative information. Verify the sequence and coverage. A cast with no observable consequence still leaves its value uncertain.
2. Check whether the follower can see the same opponent, has a weapon ready, can traverse the route and is not disabled by utility or facing another threat. Review the actual contact sequence rather than only distance or return-kill count.
3. Reach and complete the defuse before detonation. The successful plant remains an objective threat even with no surviving attackers.
4. Useful players have jobs that collect information, contest space, protect routes or set up a later commitment. The team needs a way to convert the result before time runs out. A repeated distribution alone does not establish those jobs.
5. No. It could have been necessary to avoid a squeeze or exploit fresh information. Judge the route, support and available alternatives before the push. Losing the duel alone is insufficient.
6. No. The player may have needed the gun, lacked a safe cast opportunity or held the ability for a trigger that never occurred. Review a specific feasible earlier use and its likely tradeoff.

For a learning session, annotate a few rounds in two passes. First record only the objective, movement, fights and visible information. Then add conditional interpretations. Revisit the notes after checking another POV or the preceding round. Keep the correction when the additional evidence changes the first reading.

## 13. Stable concepts and versioned examples

The durable concepts are support, information quality, usable space, exposure, resource tradeoffs, objective timing and adaptation. Exact ability charges, cooldowns, durations, damage, costs, projectile behavior, sound cues, detection rules and geometry belong to a Patch Window and platform. An Official Map may exist outside the current ranked pool or appear in older professional footage.

| Verified source example | Appropriate use | What needs another check |
| --- | --- | --- |
| Patch 13.08, published 2026-10-13 | Current live patch reference on the review date. Corrode's defender paths, mid geometry and A plant zone changed. Bind/Corrode entered and Ascent/Split left Competitive and Deathmatch queues. [R2] | The tournament's patch and map pool, exact lineups and site masks, later hotfixes. |
| Patch 13.06, published 2026-09-22 | Warden introduction and Performance Score changes show why old weapon and scoreboard assumptions become stale. [R3] | Any broadcast's metric definitions and overlay; ACS should not silently mean Performance Score. |
| Patch 12.00, published 2026-01-06 | Breeze rework and wall-penetration changes on Haven/Corrode demonstrate why old geometry and spam examples need versions. [R4] | Whether a particular saved lineup still works on the source's version. |
| Patch 11.08 | Changed rifle spray tuning, utility cooldowns, Cypher and Killjoy behavior, among other systems. [R5] | The full intervening change history before using a value as current. |
| Patch 9.10 | Regen Shield introduction and delayed utility-report feedback are documented historical changes. [R6] | Current item tuning and HUD behavior in the source recording. |
| Bacon9's Split wall/orb diagrams | A historical case study in adjusting control and counterplay. [B2] | Chronology, lineup validity, team intent and present-day optimal composition. |
| Trick's 2024 movement and utility clips | Teaching examples for positioning, team support and timing. [C1] [C2] | Exact contemporary mechanics and geometry; they are not current-patch demonstrations. |
| TDAWGG's 2026-10-13 Ascent clip | A recent explanation of choosing information checks and clearing angles. [C3] | Ranked pool eligibility and each specific jump spot or penetration claim. |

The latest public live patch does not identify the patch used by a professional event. Bind comparisons to the recording's Patch Window, Competition Phase and roster revision. When that context is unknown, keep the version-sensitive conclusion unknown rather than borrowing today's rules.

## 14. Source index and review status

Archive work covered the complete synchronized local snapshot of **2,054 saved posts**, rather than only the newest 200. The expanded discovery pass assigned **636 candidates**, then subject-screened all **1,418 initially excluded records** and recovered **146 additional candidates**. Every one of the final **782 candidate records** received a source-specific disposition; **1,272 other records** were excluded by their actual subject. Candidate means potentially relevant or ambiguous, not necessarily an instructional guide. Exact status totals, links, reasons and modality limits are in the [complete source ledger](valorant-bookmark-source-ledger.md).

The foundation index below retains the original sources. Expansion sources are linked in the three companions and the full ledger. Researchers read substantive archived articles, complete recovered threads and linked guide bodies; recovered caption text was read in full. Most moving media received timestamped visual sampling. Caption-only linked videos, absent or unretrieved tracks, incomplete diagrams and missing replies remain explicit. No source received uninterrupted audiovisual review, and no current-game recipe or detector was validated. Archive reads after the supported foreground sync were read-only; one image enrichment failed.

| ID | Source | Reviewed extent and use |
| --- | --- | --- |
| B1 | Bacon9, [Turning Team-fighting From Art Into Science](https://x.com/i/article/2108648555196153856), saved via [post](https://x.com/Howsthebacon9/status/2108667631851184438), 2026-10-09 | Full archived body. Eight linked short visual examples inspected as ordered sampled frames, plus thumbnails. Where/how/when, proactive/receiving and coordination lens. Full PRX-T1 Map Games and comms not reviewed. |
| B2 | Bacon9, [The Chess Game Of Professional Valorant: through the perspective of Split Viper utility](https://x.com/i/article/2106085868519751680), saved via [post](https://x.com/Howsthebacon9/status/2106089899816366389), 2026-10-02 | Full archived body and four strategy diagrams visually inspected. Historical control/counterplay example. Timeline and intention remain the author's interpretation. |
| B3 | Elevated, [The Demise of Sentinels: Highly Exaggerated](https://x.com/i/article/2107960832634286080), saved via [post](https://x.com/ElevatedSpeaks/status/2107999779959845038), 2026-10-08 | Full archived body. Composition problem-solving and meta uncertainty. Graph datasets and statistical claims not independently reproduced; chronology not treated as authoritative. |
| B4 | [Haven playbook shared by Elevated](https://docs.google.com/document/d/13MLvKTYGWOjPlaAo6rw6S1zyH95kSh_HbVrjEiRv2yA/edit?usp=sharing), [older saved post](https://x.com/ElevatedSpeaks/status/1799830097765228851), 2024-06-09 | Entire exported text read. Public title is Copy of Haven. Opening map inspected; strategy diagrams were broken. Elevated's sharing is established, authorship is not. Historical defaults, conditional pivots, defense and planned retakes. |
| C1 | Trick, [How to create and apply effective utility usage](https://x.com/TrickVAL/status/1828901180618981490), 2024-08-28, 7:51 | Full public English auto-caption track read, 16 sampled frames inspected. Lineup purpose, support position and timing; strategy-board examples, not proof of actual ability coverage. |
| C2 | Trick, [How to move like Less](https://x.com/TrickVAL/status/1777149434578469022), 2024-04-08, 3:45 | Full public English auto-caption track read, 15 sampled frames and a focused frame sequence inspected. Movement/shooting explanation and paused broadcast examples. No exact input or velocity validation. |
| C3 | TDAWGG, [How to properly peek and move depending on information](https://x.com/tdawggVAL/status/2110120151282807084), 2026-10-13, 7:57 | Full public English auto-caption track read, 16 sampled frames and a focused jump-spot sequence inspected. Anticipation, exposure and custom-map explanations. No guarantee of safe map spots. |
| C4 | Team Liquid, [How Sliggy watches every game of Valorant](https://teamliquid.com/articles/sliggy-valorant-costreaming), 2025 interview | Text reviewed, especially his own account of early buy rounds, game plans and minimap-based analysis. Linked video not reviewed. Page displays inconsistent dates; exact date is not used here. |
| C5 | Sero, [In-Depth Guide to Defaulting](https://www.youtube.com/watch?v=vcnZdu2lDDQ), 2022-07-10, 11:55 | Full English auto-caption transcript read. Footage **not reviewed**. Definitions, active/passive defaults, grouping, lurks and conditioning. Absolute trade, Spike-position and smoke-range claims qualified. |
| C6 | Riot/VCT, [DECODED retake lesson with ShahZaM](https://www.youtube.com/watch?v=SS-ALyROUTQ), 2021-07-28, about 8:08 | Full English transcript read, caption authorship unspecified or authored. Selected overhead sequence at 3:18-3:26 inspected. Full footage not watched. Historical retake coordination; no save-policy attribution. |
| C7 | Dignitas, shxnveer, [The Art of Defaulting in VALORANT](https://dignitas.gg/articles/the-art-of-defaulting-in-valorant), 2022-08-02 | Full text read as background. Diagrams unreviewed. Fixed distributions and kill-focused framing were not adopted as universal requirements. |
| R1 | Riot, [Beginner's Guide](https://playvalorant.com/en-us/news/announcements/beginners-guide/), 2024-08-02 | Page text reviewed for objective, buying, classes, stopping before shooting and communication. Embedded videos not reviewed. Old roster/map counts excluded. |
| R2 | Riot, [Patch 13.08](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-08/), 2026-10-13 | Current notes read, especially Corrode geometry and queue changes. Text supports change provenance; no new map measurements or lineup tests. |
| R3 | Riot, [Patch 13.06](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-06/), 2026-09-22 | Notes read for Warden, Performance Score and HUD/system changes. Excluded alternate-mode mechanics from standard-game explanations. |
| R4 | Riot, [Patch 12.00](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-12-00/), 2026-01-06 | Relevant map, penetration and ability changes read. Historical examples require intervening patch checks. |
| R5 | Riot, [Patch 11.08](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-08/) | Relevant utility, Sentinel and rifle gunplay sections read. Historical change provenance, not a complete current value table. |
| R6 | Riot, [Patch 9.10](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-9-10/) | Regen Shield and combat-report feedback sections read. Historical item/system provenance. |
| R7 | Riot, [Arsenal](https://playvalorant.com/en-us/arsenal/) | Weapon-category page inspected as a navigation source. Not used as a complete validated current price/damage database. |
| R8 | Riot, [Patch 1.11](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-11/) | Round-ending/custom settings and saved-gear economy sections read. Historical survival-credit rule provenance; rollback notice prevents assuming availability on any date from the original announcement alone. |
| R9 | Riot, [The State of Hit Registration](https://playvalorant.com/en-us/news/dev/the-state-of-hit-registration/), 2020-08-06 | Text and case explanations read. Supports caution about rendering versus authoritative results; embedded case videos not reviewed. |
| R10 | Riot, [On Peeker's Advantage and Ranked](https://playvalorant.com/en-us/news/game-updates/04-on-peeker-s-advantage-ranked/), 2020-05-13 | Technical movement/rendering explanation read. Beta-era numerical latency claims and ranked policies excluded. |
| R11 | Riot, [Replays: Everything You Need to Know](https://playvalorant.com/en-us/news/dev/replays-everything-you-need-to-know/), 2025-09-16 | Replay controls and known-limitation text read. Launch-era description, not a claim every limitation remains in every later version. |
| R12 | Riot, [Patch 1.03](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-03/), 2020-07-07 | Competitive overtime and reset section read. Historical mode distinction; exact reset values not promoted to a current universal specification. |
| D1 | Community-operated [VALORANT Wiki: Game Modes](https://wiki.playvalorant.com/en-us/Game_Modes) and [Unrated](https://wiki.playvalorant.com/en-us/Unrated) | Relevant plant/defuse and gameplay text reviewed to explicitly corroborate the postplant elimination exception. Secondary source, not Riot-authored despite the domain. |

### Selected expansion sources

This compact teaching index is a navigation aid. The complete ledger, including less prominent and older sources, is the authority for coverage.

| Source | Substantive extent reviewed | Where it adds context |
|---|---|---|
| [Aplox: building strats](https://threadreaderapp.com/thread/1638916582536777734.html) | Complete 26-post mirror and seven images | Player strengths, contestable areas and conditional protocols |
| [Mungus: team setup](https://threadreaderapp.com/thread/1651633164635316226.html) | Complete 11-post mirror and five images | Coordination, strategy tests and competition rehearsal |
| [DDK: resets](https://threadreaderapp.com/thread/1699925523315511499.html) | Complete 15-post mirror and five images | Noise, position changes, weak-side control and clock cost |
| [Derke: duelist roles](https://x.com/Derke/status/1631119757180108800) | Complete public author thread | Supported entry, agent value, adaptation and practice |
| [MikesHD: defense macro/micro](https://docs.google.com/document/d/1RZDnBrlbcbLDlxcNTlPoUw2MFVoUdwbHyo3Fxfape1c/edit?usp=sharing) | Complete public document; supporting statistics not available | Conditional anchor, information and rotation questions across seven maps |
| [Kyo: Haven information failure](https://x.com/kyoVALOch/status/1922124644284572061) | Complete static guide and all diagrams | Information loss and deliberate commitment under uncertainty |
| [nitr0: IGL checklist lesson](https://www.youtube.com/watch?v=o6Kj03XP00Q) | Complete recovered captions; selected public checklist stills read; small/cropped checklist pages and full video visuals remain incomplete | Composition, resources, prior rounds and shared action cues |
| [Viscose: task-specific aim practice](https://www.youtube.com/watch?v=yqyy4j32hWk), [later failure cases](https://www.youtube.com/watch?v=KwCzQmSx-p0) | Both complete recovered caption tracks; X previews sampled; full linked visuals unreviewed | Error diagnosis, difficulty, score versus skill and transfer limits |
| [Cookie: execute types](https://www.youtube.com/watch?v=NoITPuVFOIg), [Fadezis: straight executes](https://www.youtube.com/watch?v=voc2-b49I_k) | Complete recovered captions; selected diagrams inspected | Entry shapes, contributions, pressure and pivot conditions |
| AoShylt, multilingual and English utility collections | Every candidate post dispositioned; stills and video samples inspected where available | Remote support, sensor footprints, counter-utility, effect windows and source-date geometry |
| [Coach Potatoes: Haven playbook](https://www.patreon.com/CoachPotatoes/posts/premier-playbook-95542611) | All 26 pages and diagrams read; patch 7.12; linked POV recordings unreviewed | Flood versus set-retake, information branches and preserving a postplant resource; one ambiguous trigger and one explicitly untested default retained |
| [NRG Ethan: IGL lesson](https://www.youtube.com/watch?v=1R2iYhtjNOY) | Complete recovered 26-minute caption track; teaser visuals and instructions sampled | Explicit shared responsibilities, buys and retake action cues |
| [Lorys/minigod: moving targets](https://www.youtube.com/watch?v=DP954gl592E), [Viscose/Laura: movement reading](https://www.youtube.com/watch?v=OJcE6lRTipM) | Both complete available caption exports read; linked demonstrations remain partial | Prepared timing versus active reading, target acceleration and conditional correction |
| [EliGE: peeking](https://www.youtube.com/watch?v=9WF1LeGhPyQ), [DDK: donk breakdown](https://www.youtube.com/watch?v=a1bjb0sN-QU) | Complete recovered caption tracks; source-specific visual limits in ledger | Preparing a fight, time/teammate constraints, analyst exercises versus a player's actual routine |
| [ValCoach: map control](https://x.com/ValCoach_co/status/1651341499601412098), [Mungus: VOD review](https://x.com/MungusDGiant/status/1648006542392696848) | Complete identified authored threads and all explanatory stills | Entry options, information/reclear obligations and composition-led review; schematic circles and clock bands remain teaching heuristics |
| [Billions: dry runs](https://x.com/BillionsVal/status/1860994088184484162), [miked: team building](https://x.com/mikedvalorant/status/2029260948054196661) | Complete identified guides through their conclusions | Responsibilities, simulated responses and shared expectations; no guaranteed winning formula |
| [minigodcs: Bucher case study](https://www.youtube.com/watch?v=VN4b2c_CdIo), [FNATIC/Derke: Jett tutorial](https://www.youtube.com/watch?v=0Ho-_WwNDvU) | Both complete recovered caption tracks; bounded demonstration stills | Individual error diagnosis and supported entry; historical kit, price and timing details require patch checks |
| [Team Liquid Bind playbook](https://docs.google.com/presentation/d/1lfTXpWYyIVWvwNZPobkyDS5-xXogAORJOGoBEtlPv5g/edit?usp=sharing) | All 37 slide bodies and diagrams; seven linked round excerpts with caption windows and 20 stills | Historical setups, support and postplant choices; distinct statistical denominators; full broadcasts and current lineup reproduction unreviewed |

Several older openers remain incomplete, while others now have full continuations. Use the individual ledger record rather than the former opener-only reading queue. Repeated clips and duplicated links do not count as independent tactical corroboration.

## 15. Gaps and update priorities

The theory chapters cover round phases, economy, control, information, roles, angle clearing, movement/shooting, spacing/trading, utility, defaults, executes, rotations, defense, retakes/postplants and team decisions. They provide beginner explanations and contextual review examples. This is a general reference, not a validated model of every agent, map or team.

Remaining limits matter when using it for analysis.

- Full older X threads remain incomplete where bounded public recovery could not obtain the continuations. Several substantial threads were recovered in full; the ledger distinguishes them from opener-only records.
- Auto-captions and sampled visuals provide substantive video review, but not uninterrupted audio review or verification of every demonstration. Freeze frames and coach scrubbing cannot supply gameplay timing measurements.
- The quoted professional rounds were not reviewed as complete Map Games. Team comms, rehearsal plans and intent remain unavailable. Article authors' causal claims stay attributed interpretations.
- Exact plant, defuse, fuse, round-timer and full credit-table values are not provided as a verified current specification. Use the source recording's HUD and a separately checked mode/patch ruleset for calculations. This guide should not become a numerical detector configuration.
- The planted-Spike elimination exception has explicit community-wiki corroboration. Riot's general objective explanation is consistent with it, but explicit Riot-authored wording of the exception was not recovered. The embedded iiTzTimmy video could not be reviewed.
- No map lineup, wall penetration recipe, ability radius or detector threshold was tested in the current game. Patch provenance does not validate a visual detector or a geometry asset.
- No annotation examples were calibrated against a labeled VOD corpus. Confidence labels are qualitative. Observability varies by broadcast overlay and POV.
- This file has no private-recording evidence or analyzer implementation changes. The paused Ascent trainer remains outside scope; historical Ascent research did not resume or modify it.

The remaining full-source work requires complete readable speech for the exact captionless lessons, access to the individually gated or private sources, and further visual review of named demonstrations. Current native speech assets are not installed; none were installed for this task. The supported bounded reference remains usable without treating those unknown layers as irrelevant. Prioritize precise factual labels such as cast, crossing, sighting and objective interaction before broader judgments such as weak team-fighting or bad decision-making.

[B1]: https://x.com/i/article/2108648555196153856 "Bacon9: Turning Team-fighting From Art Into Science"
[B2]: https://x.com/i/article/2106085868519751680 "Bacon9: Split Viper utility and counterplay"
[B3]: https://x.com/i/article/2107960832634286080 "Elevated: The Demise of Sentinels: Highly Exaggerated"
[B4]: https://docs.google.com/document/d/13MLvKTYGWOjPlaAo6rw6S1zyH95kSh_HbVrjEiRv2yA/edit?usp=sharing "Haven playbook shared by Elevated"
[C1]: https://x.com/TrickVAL/status/1828901180618981490 "Trick: Effective utility usage"
[C2]: https://x.com/TrickVAL/status/1777149434578469022 "Trick: Movement guide with Less examples"
[C3]: https://x.com/tdawggVAL/status/2110120151282807084 "TDAWGG: Peeking and movement with information"
[C4]: https://teamliquid.com/articles/sliggy-valorant-costreaming "Sliggy interview in Team Liquid"
[C5]: https://www.youtube.com/watch?v=vcnZdu2lDDQ "Sero: In-Depth Guide to Defaulting"
[C6]: https://www.youtube.com/watch?v=SS-ALyROUTQ "Riot/VCT: DECODED retake with ShahZaM"
[R1]: https://playvalorant.com/en-us/news/announcements/beginners-guide/ "Riot Beginner's Guide"
[R2]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-08/ "Riot Patch 13.08"
[R3]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-06/ "Riot Patch 13.06"
[R4]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-12-00/ "Riot Patch 12.00"
[R5]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-08/ "Riot Patch 11.08"
[R6]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-9-10/ "Riot Patch 9.10"
[R7]: https://playvalorant.com/en-us/arsenal/ "Riot Arsenal"
[R8]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-11/ "Riot Patch 1.11"
[R9]: https://playvalorant.com/en-us/news/dev/the-state-of-hit-registration/ "Riot: The State of Hit Registration"
[R10]: https://playvalorant.com/en-us/news/game-updates/04-on-peeker-s-advantage-ranked/ "Riot: Peeker's Advantage and Ranked"
[R11]: https://playvalorant.com/en-us/news/dev/replays-everything-you-need-to-know/ "Riot Replay overview"
[R12]: https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-03/ "Riot Patch 1.03"
[D1]: https://wiki.playvalorant.com/en-us/Game_Modes "Community VALORANT Wiki: Plant/Defuse game modes"
