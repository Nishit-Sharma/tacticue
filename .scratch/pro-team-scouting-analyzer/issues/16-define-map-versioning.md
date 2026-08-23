# Define all-map versioning and onboarding

Type: grilling
Status: resolved
Blocked by: 01, 05, 09

## Question

How should every Official Map's identity, geometry, callouts, side orientation, layout revisions, minimap transforms, and analyzer assets be versioned, validated, and updated so new or changed maps do not silently corrupt historical evidence?

## Answer

Maintain a versioned Official Map registry keyed by Riot map identity and effective Patch Window. Each revision owns geometry, callouts, side orientation, minimap transforms, masks, templates, and validation fixtures with checksums and provenance. Historical Map Games retain their resolved map revision even after a new revision ships.

Unknown or ambiguous revisions block position-derived claims rather than falling back silently. Onboarding a map or revision requires metadata, assets, transform calibration, reviewed fixtures from both sides and representative HUDs, and regression checks for every supported revision. The first release covers every Official Map through this same registry; no map-specific code path may bypass it.
