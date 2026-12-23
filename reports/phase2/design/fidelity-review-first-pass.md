# YOLO desktop Figma fidelity review

**Recommendation** REQUEST_CHANGES

**Visual disposition at 1920 × 1080** 图片检测 FIX. 模型评估 SHIP. The shared token finding blocks design-system approval for both surfaces.

## CRITICAL

None observed. Both pages render live React DOM and reuse the shell and UI primitives. The image view renders a source photo with prediction-driven DOM boxes and captions. Its alternate annotated PNG comes from the detector. The evaluation renders a live HTML table, DOM meters, and data-driven metric tiles. See `frontend/src/App.tsx:57`, `frontend/src/pages/ImagePage.tsx:84`, `frontend/src/components/DetectionImage.tsx:14`, `backend/runtime.py:44`, and `frontend/src/pages/EvaluationPage.tsx:47`.

## HIGH

- **Both surfaces. Shared typography, spacing, and some colors bypass design tokens.** Core palette and font-family variables exist. Recurring spacing, text sizes, weights, and line heights are hardcoded across headings, panels, badges, and metric tiles. TypeScript class colors duplicate the CSS palette, and badge and caption colors repeat raw hex values. Route these shared styles through semantic tokens, retaining surface-specific geometry where needed. See `frontend/src/styles.css:3`, `frontend/src/styles.css:71`, `frontend/src/styles.css:109`, `frontend/src/styles.css:157`, `frontend/src/styles.css:174`, `frontend/src/styles.css:295`, and `frontend/src/lib/classes.ts:3`.

## MEDIUM

- **图片检测. One outline crosses a neighboring confidence label.** The upper-center 80.8% detection outline visibly crosses the digits in the adjacent 85.7% caption. The captions for 70.1% and 87.7% also meet and overlap along their edges. Keep all ten live detections and make their captions readable together. The render loop emits a box followed by its caption and anchors each caption to its own box. The verifier checks containment and text overflow. See `frontend/src/components/DetectionImage.tsx:19`, `frontend/src/styles.css:153`, and `scripts/verify_phase2_ui.py:64`.

## LOW

- **Both surfaces. Shell typography and alignment differ.** The Figma page title is 22 px Noto Sans SC Bold. The rendered title is 24 px and sits higher. Both font families are bundled. Status badges sit farther right. Sampled sidebar, workspace, white surface, and active image navigation fills match. See `reports/phase2/design/image-context.txt:97`, `reports/phase2/design/evaluation-context.txt:86`, `frontend/src/main.tsx:2`, and `frontend/src/styles.css:71`.
- **模型评估. Chart internals and table density differ.** Class tracks are about 718 px in the screenshot versus 640 px in Figma. Historical rows are denser and include sample counts beneath metric values. The training section starts below the matched cards and continues past the viewport. Visible data and controls remain legible. See `reports/phase2/design/evaluation-metadata.xml:49`, `reports/phase2/design/evaluation-metadata.xml:84`, and `frontend/src/styles.css:287`.

## Evidence

- Opened `reports/phase2/design/image-reference.png`, `reports/phase2/design/evaluation-reference.png`, `reports/phase2/ui/20261223T003059133674Z/image-1920.png`, and `reports/phase2/ui/20261223T003059133674Z/evaluation-1920.png`. All four images are 1920 × 1080. Inspected an in-memory magnification of the annotation area.
- Compared `reports/phase2/design/image-metadata.xml` and `reports/phase2/design/evaluation-metadata.xml` with `reports/phase2/ui/20261223T003059133674Z/ui-record.json`. The photo viewport and major image panels match within 1 px. The stage footer and all six sample captions are visible. The four main evaluation panels match within 1 px and the four headline metrics match the reference.
- Inspected the local frontend additions, detector response, and caption verifier. The UI record reports the relevant interaction checks as passing and records `passed: false` with `no_external_requests: false`. This is a static review of the specified desktop captures.
