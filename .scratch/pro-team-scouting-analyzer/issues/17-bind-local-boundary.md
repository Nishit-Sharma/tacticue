# Bind the local analyst boundary and contain legacy file routes

Type: implementation
Status: resolved
Ticket: WF-018
GitHub: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/20
Source plan: `plans/001-bind-local-boundary.md`
Blocked by: none

## Goal

Preserve Wayfinder's no-auth local-only security premise by binding both Next.js
launch modes to loopback and proving every request-derived legacy filesystem read
stays beneath its configured trusted root.

## Acceptance

- FastAPI and Next dev/start listeners bind only to `127.0.0.1`.
- Visualization, conclusion, and mask routes share one fixed-root containment
  helper and reject traversal, absolute children, same-prefix siblings, NULs,
  escaped decoded separators, symlink escapes, and unsupported file types.
- Valid legacy IDs retain their current response contracts; invalid paths reveal
  neither file contents nor resolved local paths.
- Node security regressions, full frontend lint/build, and `tools/verify.py` pass.
