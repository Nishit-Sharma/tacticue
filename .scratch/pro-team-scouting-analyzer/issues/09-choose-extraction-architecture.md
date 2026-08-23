# Choose the extraction architecture and salvage boundary

Type: grilling
Status: resolved
Blocked by: 02, 03, 05, 07

## Question

What staged extraction architecture should turn cheap broadcast indexing into deep target-footage analysis on Apple Silicon and NVIDIA, which current modules or assets remain trustworthy enough to reuse, and what must be replaced to avoid preserving the existing timer-jump and pointwise-replay failure model?

## Answer

Use explicit, persisted stages: source normalization, cheap broadcast indexing, competitive metadata reconciliation, target interval selection, deep modality extraction, temporal fusion into Broadcast/Game State, evidence derivation, and dossier analytics. Each stage consumes and emits versioned records so it can resume, be benchmarked, and be invalidated independently.

Reuse validated model weights, masks, templates, and narrow detector utilities only after golden-corpus checks. Replace the timer-jump Round segmenter, pointwise replay handling, single-video assumptions, and generic event blob as sources of truth. One shared semantic model and evidence contract serves both Apple and NVIDIA runtimes, while decode and inference execution stay hardware-specific.
