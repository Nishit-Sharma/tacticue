import os
import json
from collections import defaultdict
from typing import Dict, List, Optional
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid
from .round_phase import RoundPhase, legacy_phase_bin

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SITE_MASK_DIR = os.path.join("data", "site_masks")

# ---------------------------------------------------------------------------
# Polygon helpers
# ---------------------------------------------------------------------------
SITE_POLYGONS: Dict[str, List[Polygon]] = {}

def _canonical_site(name: str) -> str:
    n = (name or "").lower()
    if "a site" in n: return "A Site"
    if "b site" in n: return "B Site"
    if "a main" in n: return "A Main"
    if "b main" in n: return "B Main"
    if "a heaven" in n: return "A Heaven"
    if "ct spawn" in n: return "CT Spawn"
    if "t spawn" in n: return "T Spawn"
    if "mid 1" in n: return "Mid 1"
    if "mid 2" in n: return "Mid 2"
    if "mid 3" in n: return "Mid 3"
    if "market" in n: return "Market"
    if "tree" in n: return "Tree"
    if "garden" in n: return "Garden"
    if "mid" in n: return "Mid"
    return name

def load_site_polygons(map_name: str) -> None:
    global SITE_POLYGONS
    SITE_POLYGONS = {}
    mask_path = os.path.join(SITE_MASK_DIR, f"{map_name}.json")
    # Fallback path
    if not os.path.exists(mask_path):
        mask_path = os.path.join("site_masks", f"{map_name}.json")
        
    if not os.path.exists(mask_path):
        print(f"⚠️  Site mask for {map_name} not found. Locations will be 'Unknown'.")
        return
        
    try:
        with open(mask_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for orig, pts in raw.items():
            canon = _canonical_site(orig)
            try:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = make_valid(poly)
                SITE_POLYGONS.setdefault(canon, []).append(poly.buffer(1.5))
            except Exception:
                continue
        print(f"Loaded site mask for {map_name} with {sum(len(v) for v in SITE_POLYGONS.values())} polygons.")
    except Exception as e:
        print(f"Error loading site mask: {e}")

def loc_from_point(x: float, y: float) -> str:
    if not SITE_POLYGONS:
        return "Unknown"
    p = Point(x, y)
    for name, polys in SITE_POLYGONS.items():
        for poly in polys:
            try:
                if poly.contains(p):
                    return name
            except Exception:
                pass
    return "Unknown"

# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def get_time_bin_ms(rel_ms: int) -> str:
    if rel_ms < 30_000:
        return "early_round"
    if rel_ms < 60_000:
        return "mid_round"
    return "late_round"


def _phase_to_time_bin(phase: Optional[str]) -> Optional[str]:
    if not phase:
        return None
    normalized = str(phase).lower().strip()
    if normalized == RoundPhase.EARLY.value:
        return legacy_phase_bin(RoundPhase.EARLY)
    if normalized == RoundPhase.MID.value:
        return legacy_phase_bin(RoundPhase.MID)
    if normalized == RoundPhase.LATE.value:
        return legacy_phase_bin(RoundPhase.LATE)
    if normalized == RoundPhase.END.value:
        return "end_round"
    return None


def _frame_time_bin(frame_events: List[Dict], start_ts: int, ts: int) -> str:
    for ev in frame_events:
        details = ev.get("details", {}) if isinstance(ev.get("details"), dict) else {}
        explicit_bin = details.get("round_phase_bin")
        if explicit_bin in {"early_round", "mid_round", "late_round", "end_round"}:
            return explicit_bin
        from_phase = _phase_to_time_bin(details.get("round_phase"))
        if from_phase:
            return from_phase
    return get_time_bin_ms(ts - start_ts)

# ---------------------------------------------------------------------------
# Round segmentation (robust)
# ---------------------------------------------------------------------------
def segment_events_into_rounds(events: List[Dict], canonical_rounds: Optional[List[Dict]] = None) -> List[Dict]:
    if not events:
        return []

    events_sorted = sorted(events, key=lambda ev: int(ev.get("timestamp_ms", 0)))

    if canonical_rounds is not None:
        rounds: List[Dict] = []
        for r in sorted(
            canonical_rounds,
            key=lambda row: int(row.get("round", row.get("number", 0))),
        ):
            start_ts = int(r.get("start_ts", 0))
            end_ts = int(r.get("end_ts", start_ts))
            round_events = [
                ev for ev in events_sorted
                if start_ts <= int(ev.get("timestamp_ms", 0)) < end_ts
            ]
            rounds.append({
                "round": int(r.get("round", r.get("number", 0))),
                "start_ts": start_ts,
                "end_ts": end_ts,
                "events": round_events,
                "details": r.get("details", {}) if isinstance(r.get("details"), dict) else {},
            })
        return rounds

    grouped_by_round: Dict[int, List[Dict]] = defaultdict(list)
    for ev in events_sorted:
        details = ev.get("details", {}) if isinstance(ev.get("details"), dict) else {}
        rn = details.get("round_number")
        if isinstance(rn, bool):
            rn = None
        elif isinstance(rn, (int, float)):
            rn = int(rn)
        elif rn is not None:
            try:
                rn = int(str(rn).strip())
            except Exception:
                rn = None
        if isinstance(rn, int) and rn > 0:
            grouped_by_round[rn].append(ev)

    if grouped_by_round:
        rounds: List[Dict] = []
        for rn in sorted(grouped_by_round.keys()):
            round_events = grouped_by_round[rn]
            starts = [
                int(ev["timestamp_ms"])
                for ev in round_events
                if ev.get("event_type") == "round_start"
            ]
            start_ts = min(starts) if starts else int(round_events[0]["timestamp_ms"])
            end_ts = int(round_events[-1]["timestamp_ms"])
            rounds.append(
                {
                    "round": rn,
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                    "events": round_events,
                }
            )
        return rounds

    def to_ts(ev):
        try:
            return int(ev.get("timestamp_ms", 0))
        except Exception:
            return 0
    
    # Identify all potential round starts
    round_starts = []  # (timestamp, round_number_or_none, source)
    
    for e in events_sorted:
        if e.get("event_type") == "round_start":
            details = e.get("details", {})
            rn = details.get("round_number")
            rn = int(rn) if isinstance(rn, (int, float)) else None
            source = details.get("source", "unknown")
            round_starts.append((int(e["timestamp_ms"]), rn, source))
            
    # De-duplicate close timestamps (within 5s)
    unique_starts = []
    if round_starts:
        unique_starts.append(round_starts[0])
        for current in round_starts[1:]:
            last = unique_starts[-1]
            if current[0] - last[0] > 5000:
                unique_starts.append(current)
            elif current[1] is not None and last[1] is None:
                # Replace imprecise start with precise one (with round number)
                unique_starts[-1] = current
    
    # If no explicit starts, fallback to simple time gaps (if long enough)
    if not unique_starts:
        ts_list = [to_ts(e) for e in events_sorted]
        if len(ts_list) > 1:
            diffs = [b - a for a, b in zip(ts_list[:-1], ts_list[1:])]
            if diffs:
                # Gaps larger than 20s likely indicate round breaks/replays
                for i, d in enumerate(diffs):
                    if d > 20000:
                        unique_starts.append((ts_list[i+1], None, "gap"))
    
    # Ensure we have at least one start at 0 if nothing else found
    if not unique_starts:
        unique_starts = [(to_ts(events_sorted[0]), 1, "auto")]
    elif unique_starts[0][0] > 10000:
        # If first round starts late, insert a "Round 1" at beginning of observed timeline
        # assuming video starts with gameplay
        unique_starts.insert(0, (to_ts(events_sorted[0]), 1, "auto"))

    rounds: List[Dict] = []
    
    # Infer missing round numbers
    # Logic: If we have Round 1 ... Round 3, infer Round 2 exists between them
    # Logic: If we have None, just increment from previous
    
    corrected_starts = []
    last_valid_round_num = 0
    
    for i, (ts, rn, src) in enumerate(unique_starts):
        if rn is not None:
            # Fill gaps if we jumped ahead (e.g. 1 -> 3)
            if rn > last_valid_round_num + 1:
                gap = rn - (last_valid_round_num + 1)
                # We can't retroactively insert timestamps easily without knowing where they split
                # For now, just accept the jump but log it
                pass
            last_valid_round_num = rn
        else:
            last_valid_round_num += 1
            rn = last_valid_round_num
        corrected_starts.append((ts, rn))
        
    # Build round objects
    for i, (s_ts, s_rn) in enumerate(corrected_starts):
        next_start = corrected_starts[i + 1][0] if i + 1 < len(corrected_starts) else None
        
        # Filter events for this round
        round_events = [
            ev for ev in events_sorted 
            if ev["timestamp_ms"] >= s_ts and (next_start is None or ev["timestamp_ms"] < next_start)
        ]
        
        if not round_events:
            continue
            
        rounds.append(
            {
                "round": s_rn,
                "start_ts": s_ts,
                "end_ts": round_events[-1]["timestamp_ms"],
                "events": round_events,
            }
        )
        
    return rounds

# ---------------------------------------------------------------------------
# Position analysis and summaries
# ---------------------------------------------------------------------------
def _events_by_ts(events: List[Dict]) -> Dict[int, List[Dict]]:
    by = defaultdict(list)
    for e in events:
        if e.get("event_type") == "agent_detection":
            by[int(e["timestamp_ms"])].append(e)
    return by

def _event_location(ev: Dict) -> str:
    try:
        det = ev.get("details", {})
        # Prefer detector-provided location when available
        if isinstance(det, dict) and det.get("location") and det.get("location") != "Unknown":
            return _canonical_site(det.get("location"))
        
        # Fallback to coordinate lookup (minimap normalized coordinates 0-335)
        cx = det.get("center_x")
        cy = det.get("center_y")
        
        # If center is missing, try bbox center
        if cx is None and det.get("bbox"):
            bbox = det["bbox"]
            if len(bbox) == 4:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                
        if cx is None or cy is None:
            return "Unknown"
            
        return _canonical_site(loc_from_point(float(cx), float(cy)))
    except Exception:
        return "Unknown"

def _top_locations(frames: List[List[Dict]], team_label: str, max_items: int = 2, min_conf: float = 0.6) -> str:
    if not frames:
        return "unknown"
    SPAWNS = {"CT Spawn", "T Spawn"}
    counts: Dict[str, int] = {}
    total_count = 0
    had_any = False
    
    for fe in frames:
        # Collect per-frame locations for the specified team
        frame_locs = []
        for ev in fe:
            det = ev.get("details", {})
            if team_label in det.get("class_name", ""):
                loc = _event_location(ev)
                if loc and loc != "Unknown":
                    frame_locs.append(loc)
        if not frame_locs:
            continue
        had_any = True
        # Suppress spawn locations if other regions exist in the same frame
        non_spawn = [l for l in frame_locs if l not in SPAWNS]
        chosen = non_spawn if non_spawn else frame_locs
        for loc in chosen:
            counts[loc] = counts.get(loc, 0) + 1
            total_count += 1
            
    if not had_any:
        return "unknown"
    if not counts:
        return "spread out"
        
    # If we have any non-spawn counts overall, drop spawns entirely from tally
    if any(loc not in SPAWNS for loc in counts.keys()):
        counts = {k: v for k, v in counts.items() if k not in SPAWNS}
        total_count = sum(counts.values()) or total_count
        
    if not counts:
        return "spread out"
        
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_count = items[0]
    conf1 = (top_count / total_count) if total_count else 0.0
    
    if conf1 >= min_conf:
        return top_name
        
    # Consider top-2 if they represent a strong dual-mode clustering
    if len(items) >= 2:
        second_name, second_count = items[1]
        conf2 = second_count / total_count
        if (conf1 + conf2) >= 0.7 and conf2 >= 0.2:
            return f"{top_name} and {second_name}"
            
    return "spread out"

def _format_loc(loc: str) -> str:
    if not loc:
        return "unknown"
    # Normalization for display
    if loc.lower() == "middle":
        return "Mid"
    if loc.lower() == "unknown":
        return "spread out"
    return loc

def summarize_rounds(events: List[Dict], rounds_data: Optional[List[Dict]] = None) -> List[str]:
    rounds = segment_events_into_rounds(events, canonical_rounds=rounds_data)
    out: List[str] = []
    for r in rounds:
        by_ts = _events_by_ts(r["events"])
        if not by_ts:
            # Skip empty rounds
            continue
            
        start = r["start_ts"]
        bins = {"early_round": [], "mid_round": [], "late_round": [], "end_round": []}
        for ts, frame_events in by_ts.items():
            tb = _frame_time_bin(frame_events, start, ts)
            bins.setdefault(tb, []).append(frame_events)
            
        # Top locations per bucket
        atk_e = _format_loc(_top_locations(bins["early_round"], "Enemy"))
        dfn_e = _format_loc(_top_locations(bins["early_round"], "Ally"))
        atk_m = _format_loc(_top_locations(bins["mid_round"], "Enemy"))
        dfn_m = _format_loc(_top_locations(bins["mid_round"], "Ally"))
        atk_l = _format_loc(_top_locations(bins["late_round"], "Enemy"))
        dfn_l = _format_loc(_top_locations(bins["late_round"], "Ally"))

        # Spike site (prefer explicit A/B based on nearby site detections)
        site_letter = None  # 'A' or 'B'
        plants = [e for e in r["events"] if e.get("event_type") == "spike_planted"]
        if plants:
            spk = int(plants[0]["timestamp_ms"])
            a_hits = 0
            b_hits = 0
            for ts, frame_events in by_ts.items():
                if abs(ts - spk) <= 8_000:
                    for ev in frame_events:
                        loc = _event_location(ev)
                        if loc == "A Site":
                            a_hits += 1
                        elif loc == "B Site":
                            b_hits += 1
            if a_hits or b_hits:
                site_letter = 'A' if a_hits >= b_hits else 'B'
                
        suffix = f", Bomb planted in {site_letter}" if site_letter else ", Round ended before bomb plant"
        out.append(
            f"Round {r['round']}: Early round, Enemy in {atk_e}, Allies in {dfn_e}. "
            f"Mid round, Enemy in {atk_m}, Allies in {dfn_m}. "
            f"Late round, Enemy in {atk_l}, Allies in {dfn_l}{suffix}"
        )
    return out

def analyze_positions(events: List[Dict], rounds_data: Optional[List[Dict]] = None) -> Dict[str, Dict[str, Dict[str, List[str]]]]:
    patterns = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rounds = segment_events_into_rounds(events, canonical_rounds=rounds_data)
    for r in rounds:
        by_ts = _events_by_ts(r["events"])
        if not by_ts:
                continue
        start = r["start_ts"]
        # Determine destination preference
        dest = "Unknown"
        plants = [e for e in r["events"] if e.get("event_type") == "spike_planted"]
        if plants:
            spk = int(plants[0]["timestamp_ms"])
            a_hits = 0
            b_hits = 0
            for ts, frame_events in by_ts.items():
                if abs(ts - spk) <= 5_000:
                    for ev in frame_events:
                        loc = _event_location(ev)
                        if loc == "A Site":
                            a_hits += 1
                        elif loc == "B Site":
                            b_hits += 1
            if a_hits or b_hits:
                dest = "A Site" if a_hits >= b_hits else "B Site"
                
        if dest == "Unknown" and by_ts:
            # Try to infer from last known location
            last_ts = max(by_ts.keys())
            last_events = by_ts[last_ts]
            sites = [_event_location(ev) for ev in last_events]
            sites = [s for s in sites if s in {"A Site", "B Site"}]
            if sites:
                dest = max(set(sites), key=sites.count)
                
        # Aggregate per time bin and team
        SPAWNS = {"CT Spawn", "T Spawn"}
        for ts, frame_events in by_ts.items():
            tb = _frame_time_bin(frame_events, start, ts)
            for team in ("Enemy", "Ally"):
                # Choose a representative location for this frame and team
                frame_locs = []
                for ev in frame_events:
                    det = ev.get("details", {})
                    if team in det.get("class_name", ""):
                        loc = _event_location(ev)
                        if loc and loc != "Unknown":
                            frame_locs.append(loc)
                if not frame_locs:
                    continue
                non_spawn = [l for l in frame_locs if l not in SPAWNS]
                chosen_list = non_spawn if non_spawn else frame_locs
                # Use the most frequent location in this frame
                chosen = max(set(chosen_list), key=chosen_list.count)
                side = "Observed"
                patterns[f"{team}-{side}"][tb][chosen].append(dest)
    return patterns


def _is_impossible_site_mapping(location: str, destination: str) -> bool:
    l = (location or "").lower().strip()
    if l.startswith("a ") or l == "a site":
        return destination == "B Site"
    if l.startswith("b ") or l == "b site":
        return destination == "A Site"
    return False


def generate_conclusions(patterns: Dict[str, Dict[str, Dict[str, List[str]]]]) -> List[str]:
    conclusions: List[str] = []
    for team_side, bins in patterns.items():
        team, side = team_side.split("-", 1)
        for tb, locs in bins.items():
            for loc, dests in locs.items():
                if not dests:
                    continue
                mc = max(set(dests), key=dests.count)
                conf = dests.count(mc) / len(dests)
                # Prevent impossible mappings
                if _is_impossible_site_mapping(loc, mc):
                    continue
                if mc in {"A Site", "B Site"} and conf >= 0.6 and len(dests) >= 2:
                    subj = "enemy" if team == "Enemy" else "ally"
                    side_text = "" if side.lower() == "observed" else f" ({side.lower()})"
                    conclusions.append(
                        f"If the {subj}{side_text} team is spotted in '{loc}' during the '{tb}', they are likely to end at the '{mc}' bomb site (seen in {conf:.0%} of cases)."
                    )
    return conclusions


