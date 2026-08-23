# Visual extraction architectures and pretrained baselines

Research date: 2026-08-23

## Decision

Use **specialized, layout-normalized ROI extractors followed by deterministic temporal fusion**. Do not train one full-frame, end-to-end video model.

The smallest viable stack is:

1. Verify the broadcast state and HUD layout, then crop normalized player-side-rail, killfeed, minimap, scoreboard, and objective ROIs.
2. Establish a deterministic OpenCV template/photometric baseline for finite icons and UI states.
3. Keep the existing Tesseract 5 LSTM OCR path for killfeed player names, constrained to the known ten-player roster.
4. Derive Ability Use and spike/objective events from legal, debounced state transitions. Temporal fusion is ordinary code, not a learned video model.
5. Fine-tune **MobileNetV3-Small** only for fixed-size icon/state crops that the template baseline cannot classify reliably.
6. Fine-tune **YOLO11n on the relevant ROI crop**, not the full frame, only where object localization remains necessary (most plausibly minimap icons and variable killfeed row/icon placement).

This is a stack, not one monolith. It lets the project add a model only where reviewed real-media evidence shows one is needed, keeps OCR out of the vision checkpoint, prevents a replay or HUD-package failure from corrupting every output, and fits the existing CPU/Core ML/ONNX semantic boundary.

## Why a monolithic model is not supported

None of the reviewed pretrained models directly recognizes VALORANT Ability State, Ability Use, killfeed fields, or spike transitions. Torchvision's MobileNet weights are ImageNet classifiers, while Ultralytics' YOLO11 detection weights are trained on the 80 COCO classes; both require domain fine-tuning for these UI semantics. [Torchvision MobileNetV3 documentation](https://docs.pytorch.org/vision/main/models/mobilenetv3.html) · [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11)

A full-frame multi-task model would also combine problems that do not share a useful output:

- player rails are ten persistent, nearly fixed slot-state time series;
- killfeed names are variable text from a known roster;
- weapon, headshot, assist, agent, and spike marks are finite icons;
- minimap facts are detections that feed tracking;
- Ability Use and objective events are transitions between observations, not single-frame objects.

At 1080p, these are small elements in distant frame regions. Resizing the whole frame to a detector input spends most pixels on gameplay that is irrelevant to the structured UI and shrinks the evidence of interest. Cropping first preserves effective resolution, allows different sampling rates, and makes layout/package failure explicit.

No temporal neural architecture is justified. The broadcast UI already exposes the ten players' abilities as persistent state. The model need only read each state; deterministic transition code can turn confirmed changes into events. A learned action recognizer would add training and export complexity while losing the direct, reviewable relationship between the displayed state and the emitted fact.

## Candidate comparison

### Model-free baseline: normalized ROIs plus OpenCV

OpenCV's `matchTemplate` slides a template over an image and returns a response map; normalized correlation or normalized squared difference can therefore recognize a finite icon at a fixed or tightly bounded location. Thresholding the response supports multiple occurrences. [OpenCV template-matching tutorial](https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_template_matching/py_template_matching.html)

This is the first baseline for agent portraits, ability-slot occupancy/state, weapon/headshot/assist marks, minimap icons, spike-carrier marks, and planted/defuse/detonation indicators. It is not “no vision”; it is a deterministic visual comparator with no learned checkpoint.

Its practical boundary is package variance. It works when layout registration, scale, colors, and icon rendering are stable enough for reviewed templates. It should return `unknown`, not lower its threshold or search the full frame, when the package cannot be registered. Compression, animation, palette shifts, and event-specific skins may eventually require a learned classifier.

The repository already contains OpenCV and template-matching code, so this baseline needs no dependency. The old template manager is not itself a production decision: its mutable setup and fail-open exception path must not be inherited into the evidence pipeline.

### Pretrained patch classifier: MobileNetV3-Small

MobileNetV3-Small is the preferred learned fallback for a crop whose location is already known. The official torchvision weights contain **2,542,856 parameters**, require **0.057 GFLOPs** for their documented ImageNet evaluation crop, and occupy **9.829 MB**. The architecture was designed for low-resource/mobile execution. [Torchvision source and weight metadata](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py) · [MobileNetV3 paper](https://openaccess.thecvf.com/content_ICCV_2019/papers/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.pdf)

Use its ImageNet weights only as initialization. Fine-tune separate output heads/checkpoints for semantically coherent crop families rather than creating one class list containing unrelated text, player state, and minimap objects:

- `ability-slot-state`: the finite visual state labels established by the labeling ticket plus `unknown/occluded` as an abstention outcome;
- `hud-icon`: weapon, headshot, assist, spike, and other finite killfeed/objective marks when templates miss package variation.

Do not use it to OCR player names or to infer event time. A classifier reads one prepared crop. The deterministic caller binds the crop to its player/slot/ROI and performs temporal fusion.

MobileNetV3-Small is preferable to a larger ConvNet or transformer because this is tiny-patch classification, not open-world scene understanding. If reviewed metrics show templates already meet the release gate for a crop family, do not train that checkpoint.

### Pretrained detector: YOLO11n

YOLO11n is the preferred detector fallback when the object position within an ROI genuinely varies. Ultralytics documents **2.6 million parameters**, **6.5 billion FLOPs** at 640 pixels, train/validation/inference/export support, and official export routes including ONNX, Core ML, and TensorRT. Its published pretrained classes are COCO objects, so the checkpoint must be fine-tuned and reviewed before it can name any VALORANT UI class. [Ultralytics YOLO11 model card](https://docs.ultralytics.com/models/yolo11) · [Ultralytics export documentation](https://docs.ultralytics.com/modes/export)

Use it only on a normalized minimap or killfeed ROI, with static input geometry and a small domain class list. The most credible uses are:

- locating multiple agent/minimap icons when template matching under compression, overlap, reveal styling, or rotation misses the gate;
- locating killfeed rows or variable-position icons when row anchors are not stable across accepted packages.

Do not use YOLO to recognize variable player-name text or to replace fixed-slot Ability State classification. Do not run a 640-pixel full-frame detector and assume its nano size compensates for throwing away the small UI pixels.

### OCR: keep Tesseract 5 LSTM

Tesseract 5 is already present through `pytesseract`; its current engine is LSTM-based. Its official guidance supports single-line (`--psm 7`) and single-word (`--psm 8`) segmentation, tight crops with reasonable borders, rescaling/binarization, character whitelists, and custom word lists when expected vocabulary is known. [Tesseract 5 manual](https://tesseract-ocr.github.io/tessdoc/Home.html) · [Tesseract quality guide](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html) · [Tesseract command-line modes](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html)

For killer and victim names:

- crop a single killfeed name field, not the whole feed;
- normalize contrast and scale before OCR;
- use the match's reviewed ten-player roster as the only accepted vocabulary;
- preserve raw OCR text/confidence as evidence;
- accept a player only on an unambiguous roster match; ties or out-of-vocabulary text are `unknown` and reviewable.

This does not authorize silently changing OCR output by fuzzy matching. Any edit-distance or glyph-confusion correction needs a unique winner within a reviewed threshold and must preserve the raw candidate. The map explicitly excludes a custom OCR replacement or new OCR dependency until real evidence proves OCR is the bottleneck, so transformer OCR is not an architecture candidate now.

## Per-signal architecture

| Signal | Smallest model-free path | Pretrained fallback | Temporal/output rule |
| --- | --- | --- | --- |
| Ten-player Ability State | Register the live HUD; crop each player/ability slot; compare against reviewed available, consumed/cooldown, charge, ultimate-ready, empty, and unknown templates/photometric masks as the labeling taxonomy permits | MobileNetV3-Small `ability-slot-state` crop classifier | Keep a timestamped state per player and slot. Never fill across an unverified layout, replay, timeout, transition, or absent overlay. |
| Ability Use | No separate visual model: compare confirmed Ability State observations | None; improving state reading improves use detection | Emit only after a legal old-to-new state transition is stable across the chosen debounce window. Event time is the interval between the last confirmed old state and first confirmed new state, not an invented exact cast frame. |
| Killer/victim | Fixed killfeed row/name crops plus Tesseract LSTM constrained to the ten-player roster | No new OCR model in this effort | Emit a kill only when row lifecycle and identities are unambiguous. Deduplicate the same persistent row across frames. |
| Weapon/headshot/assist | Fixed row sub-ROIs and finite templates; bind assist portraits/names to the match roster | MobileNetV3-Small `hud-icon`; YOLO11n only if icon/row positions vary | Keep each subfield nullable/unknown; do not guess it from agent loadout or audio. Preserve row crop evidence. |
| Agent/composition | Structured match context and persistent rail/agent portrait templates; minimap icon templates for visual tracking | MobileNetV3-Small for portrait patches or YOLO11n on the minimap ROI | Composition/rail binding owns identity. Tracking consumes observations; it does not reclassify identities or bridge replay cuts. |
| Minimap positions/routes | Normalize the minimap ROI; match finite agent icons/team colors; feed detections to the existing deterministic tracker | YOLO11n fine-tuned on minimap crops | Track only during verified live-observer intervals. Keep raw detections even when map geometry or identity is unknown. |
| Spike/objective | Spike-carrier rail icon, dropped/carried UI, planted timer/banner, defuse progress, round outcome, and score/timer templates | MobileNetV3-Small `hud-icon` for package variation; YOLO is unnecessary when ROI anchors are stable | Enforce the legal objective state machine (`carried`, `dropped`, `planted`, `defused`, `detonated`, `not_planted`). Conflicts and skipped transitions become review items. |

### Ability visibility clarification

The all-player side rails are the primary source because they expose every player's abilities even when the minimap does not show an effect. Therefore, map visibility is not an Ability State coverage gap and minimap evidence is optional corroboration.

Coverage is still unknown when the rail itself is not safely readable: a replay, timeout, intermission, observer transition, layout/package mismatch, cropped stream, occluding graphic, blur/compression failure, or missing decoded frame. Ability Use proves a displayed consumption/state transition. It does **not** by itself prove cast target, map location, intent, or exact animation frame; those fields remain null unless another channel supplies evidence.

## Temporal fusion and fail-closed behavior

Temporal fusion should be one deterministic reducer over timestamped per-ROI observations:

1. **Gate:** require verified live-observer state and a registered HUD layout for the relevant lane.
2. **Observe:** store the raw state/class/text/icon candidate, confidence, source timestamp, detector/checkpoint identity, and crop evidence.
3. **Debounce:** require repeated agreement or a reviewed high-confidence transition rule; do not average through unknown frames.
4. **Validate:** allow only legal state transitions and cross-field bindings (known rail position, known roster, known round).
5. **Emit or abstain:** emit the narrowest supported fact; unresolved required fields, contradictory lanes, threshold-edge backend drift, and illegal transitions become `unknown`/review, never a fabricated observation.

This reducer should perform killfeed row lifecycle/deduplication, Ability Use transition derivation, objective-state transitions, and tracker resets. It is smaller and easier to test than an HMM, recurrent network, or temporal transformer. A probabilistic temporal model becomes justified only if reviewed sequences show that deterministic debouncing misses a material, measurable class of events.

For all fields, report **coverage separately from correctness**. An extractor that abstains on an unreadable package is behaving correctly; folding abstentions into a single accuracy number creates pressure to guess.

## Reference and acceleration path

Keep the reviewed PyTorch checkpoint plus deterministic preprocessing/postprocessing as the source of truth, with **CPU FP32 as the reference**. Pin the framework/exporter versions and enable deterministic algorithms where supported. PyTorch explicitly says complete reproducibility is not guaranteed across releases, platforms, or CPU/GPU even with identical seeds, so “parity” cannot mean universal bitwise identity. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.13/notes/randomness.html)

### M5 Pro

- Use PyTorch MPS for local training and rapid model bring-up; PyTorch maps the `mps` device to Metal Performance Shaders Graph and tuned MPS kernels. [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)
- Export reviewed static-shape models to native Core ML ML Programs for the production Apple path. Core ML Tools converts PyTorch models directly; ML Programs default to FP16 but can be emitted as FP32. [Core ML ML Program conversion](https://apple.github.io/coremltools/docs-guides/source/convert-to-ml-program.html)
- Keep a FP32 Core ML artifact for precision diagnosis if needed. Apple documents that FP32 ML Programs remain FP32 across compute units and may use CPU/GPU, while the Neural Engine is unavailable to a fully FP32 model. Use FP16/ALL for the performance candidate only after it passes semantic parity. [Core ML typed execution](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html)
- Do not create a second Apple abstraction unless a benchmark earns it. ONNX Runtime's CoreML provider can use ML Program, static shapes, and selected Apple compute units, but the repository already has a direct Core ML path. [ONNX Runtime CoreML provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

### ONNX and NVIDIA

Export the same reviewed checkpoint to ONNX with static shapes, then use ONNX Runtime CPU for portable comparison and TensorRT with CUDA fallback on NVIDIA. ONNX Runtime documents the TensorRT execution provider as its NVIDIA acceleration path. [ONNX Runtime TensorRT provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

Accept accelerated artifacts on final semantic outputs, not raw bitwise equality:

- same class/identity/state after shared postprocessing;
- bounded box/score drift away from operating thresholds;
- same Ability Use, killfeed, objective, and track events on the reviewed sequence;
- any threshold-edge disagreement abstains and enters review.

TensorRT documents that reduced precision changes accuracy and that different builds can select different accumulation orders/tactics, so FP16/TF32 performance results must not redefine the CPU oracle. [TensorRT accuracy considerations](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html) · [TensorRT precision and reproducible builds](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html)

## Training and evaluation implications

The architecture choice does not justify labeling every possible class up front. Start by running the model-free lanes on reviewed real broadcasts and harvest only their failures plus hard negatives:

- valid state/icon;
- visually similar wrong icon/state;
- blank slot/row;
- replay, timeout, observer transition, and overlay-absent samples;
- supported package/resolution/compression variants;
- near-transition frames, which must not be mislabeled as a stable state.

Split by **match/event package**, not adjacent frames, so nearly identical video frames do not leak between train and evaluation. Evaluate at the fact level:

- Ability State exact slot accuracy plus explicit coverage;
- Ability Use event precision/recall and whether the true transition lies inside the emitted time interval;
- killfeed event exact match and per-field exact match;
- minimap detection/identity and downstream track continuity only during verified live intervals;
- spike/objective transition exact match;
- complete false-positive review for every emitted unsupported fact.

Do not choose a larger model merely because its generic benchmark is higher. Promote a checkpoint only when the smallest preceding rung misses a named, reviewed release gate and the candidate fixes that failure without unacceptable coverage, latency, memory, export, or parity regressions.

## Concrete selection order

1. **Template/Tesseract/transition baseline** on the five-minute real fixture and a package-diverse reviewed sample.
2. **MobileNetV3-Small ability-slot classifier** if and only if Ability State template metrics miss the gate.
3. **MobileNetV3-Small HUD-icon classifier** if and only if killfeed/objective icon templates miss the gate.
4. **YOLO11n minimap ROI detector** if and only if the existing agent detector or template baseline misses minimap detection/identity gates.
5. **YOLO11n killfeed ROI detector** only if package variance defeats deterministic row/icon localization after layout registration.

Stop as soon as the measured stack meets the release gates. Do not add transformer OCR, learned temporal fusion, full-frame multi-task detection, re-identification tracking, INT8, or a larger backbone without a specific measured failure.

## Decision in one line

**Build a fail-closed ROI pipeline with templates, roster-constrained Tesseract, and deterministic temporal fusion; add MobileNetV3-Small for failed fixed-patch classification and YOLO11n only for failed variable-position ROI detection—never one monolithic full-frame model.**
