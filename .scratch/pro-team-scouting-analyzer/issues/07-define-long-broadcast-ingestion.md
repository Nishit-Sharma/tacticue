# Define long-broadcast ingestion and correction

Type: grilling
Status: resolved
Blocked by: 01, 03, 05

## Question

What is the exact ingest, fast-index, target-selection, deduplication, segmentation, identity-resolution, progressive-reporting, low-confidence review, correction, and failure contract for individual Map Game files and nine-hour multi-Series broadcasts?

## Answer

Accept local files, individual YouTube/Twitch URLs, and bulk URL lists without requiring manual clipping. Fingerprint each source, retain provider metadata, and run a cheap full-source indexing pass that classifies broadcast intervals and proposes Series and Map Game candidates. Match candidates to VLR/rib.gg metadata, select Target Team Map Games, then deep-analyze only relevant intervals while the indexer continues.

Publish progressive results as each corroborated Map Game completes. Low-confidence identities and Critical Ambiguities enter a review queue; accepted corrections become Ground Truth and invalidate only dependent stages. Jobs are idempotent and resumable at stage boundaries. Failures preserve completed artifacts and identify the exact source interval and stage that must be retried.
