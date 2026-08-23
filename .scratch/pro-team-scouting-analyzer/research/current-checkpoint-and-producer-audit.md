# Current checkpoint and observation-producer audit

Date: 2026-08-23

## Method

The three local PyTorch archives were treated as untrusted. The audit inspected
ZIP members and disassembled `data.pkl` with Python's `pickletools`; it did not
call `torch.load`, import Ultralytics model classes, or execute pickle globals.
Hashes were calculated from the local files.

## Checkpoints

| File | SHA-256 | Size | Safely recoverable metadata |
| --- | --- | ---: | --- |
| `data/model/oldmodel.pt` | `ebc8a3604ca5ad78302e6e665cefbc605976e77a97bc3848921280a54e2ecf1d` | 19,224,531 bytes | Ultralytics 8.3.40 YOLO11s detection model; embedded date 2025-07-24; dataset path ends in `Minimap_Player_Detection-1/data.yaml` |
| `data/model/newmodel.pt` | `ca5ff32936c0d08dc918cc5d972ecaaa70ae8b6bc650ce7dc4da83e46d642f70` | 19,227,859 bytes | Ultralytics 8.3.40 YOLO11s detection model; embedded date 2025-07-25; same dataset-path suffix |
| `data/model/optimized.pt` | `f6ada102d300bdd178e36fa983a214b7f1f5c5fa0137bf737e7de3a9103f6fcd` | 121,458,525 bytes | Ultralytics 8.3.170 YOLO11m detection/training archive; embedded date 2025-07-27; Kaggle path ending in the same dataset filename |

All three archives expose the same 54 labels: 27 agent names duplicated under
`Ally_` and `Enemy_`. They contain no ability, kill, trade, weapon, headshot,
assist, spike, or objective classes. `Ally_Brimstione` is misspelled while the
enemy label is `Enemy_Brimstone`.

The files are local ignored artifacts under the `/data/*` rule. They have no Git
history and no adjacent model manifest. The embedded dataset path is not a
reproducible provenance record: no dataset snapshot/hash, annotation contract,
split identity, review status, preprocessing/output contract, or held-out result
is present in a Wayfinder-readable sidecar.

## Runtime compatibility

- `ModelManifest.from_checkpoint` requires a `.pt.json` sidecar, reviewed status,
  provenance, labels, and an exact checkpoint hash. All three candidates fail
  closed before inference because the sidecars are absent.
- The current Python environment has PyTorch but not Ultralytics, torchvision,
  pytesseract, coremltools, or onnxruntime. Repository requirements mention the
  relevant packages but leave the primary PyTorch/Ultralytics versions unpinned.
- The archives reference Ultralytics pickle globals and are not reviewed
  TorchScript artifacts suitable for the current Core ML/ONNX export tools.
- The legacy `HybridDetector` can emit its own minimap `Detection` objects when
  Ultralytics is available, but it is not called by the production Wayfinder
  workflow and has no adapter to the versioned Wayfinder model contract.

## Production observation gap

The domain types for player/agent, kill, trade, utility-use, and objective facts
exist, but the repository contains no non-test `DetectedFact(...)` constructor.
Automatic media processing creates conservative broadcast/index candidates; it
does not create combat or ability facts. The backend obtains named agents,
utility, official Rounds, and analysis observations only from an explicitly
reviewed companion manifest. Without that companion, it deliberately records
that those facts remain gated.

The template library contains only Ascent and two spike-planted images. There
are no populated agent, ability, weapon, or killfeed template families, and the
spike templates are not wired to a production `DetectedFact` producer.

Therefore every required family currently lacks a production pixel-to-fact
path: Ability State, Ability Use, kill/trade, weapon/headshot/assist, player/agent
identity, and spike/objective transitions.

## Resolution

Keep the three checkpoints quarantined as minimap-agent candidates only. A
candidate may be salvaged after a reviewed manifest, safe conversion/export,
Target Team/Opponent label normalization, typo correction, and held-out corpus
evaluation. It cannot seed the ability/kill/objective lanes merely because the
weights exist. The new extraction program must build actual versioned
pixel-to-`DetectedFact` producers, using the accepted specialized ROI and
temporal-fusion architecture.
