# Method

How do we make sure a product placed into a room photo has the right physical size?
We never ask the image model to guess it. The size is computed from the photo, handed to
the model as geometry, and measured again in the result.

```
room photo ──► 1 scene measurement ──► 2 placement planning ──► 3 generation ──► 4 verification ──► accepted image
               camera, floor plane,     3D box at real size,     GPT Image 2       locate + measure      │
               metric scale, light      masks, collisions        (guide image)     in cm; retry ◄────────┘
```

## 1. Scene measurement (no generative model)

* **Camera.** LSD line segments, a RANSAC vertical vanishing point, then a joint search
  for the focal length and the room's Manhattan axes on the Gaussian sphere. With the
  wrong focal length the three line families cannot be orthogonal at once, so the score
  peaks at the right one. Level photos (verticals parallel, typical of tripods or
  "upright-corrected" real-estate photos) also get their horizon row estimated, since the
  principal point is then not the image centre. Bootstrap over segments, re-estimating the
  vertical vanishing point each time, gives the focal uncertainty; a 3% systematic floor
  is added. Weak or degenerate views fall back to a field-of-view prior and say so.
* **Benchmark.** 28 pinhole views rendered from 7 CC0 indoor panoramas have exact
  ground-truth intrinsics: see `runs/camera_benchmark/summary.md`. The reported focal sigma
  covered the true error at 2 sigma in all 28 views. A line-filtering idea (dropping
  curtains and window interiors) was benchmarked and rejected
  (`runs/camera_benchmark/ablation_line_filter_summary.md`).
* **Metric scale = camera height.** With the floor orientation known, every metric
  quantity reduces to one number, the camera height above the floor. It is estimated
  independently from:
  * doors (single-view metrology, standard leaf 203.2 cm, sigma 5 cm because the mask may
    include the frame or sill), refined with SAM 2;
  * floor-to-ceiling lines (ceiling-height prior);
  * Depth Anything V2 metric depth.
  The sources are fused by inverse variance, with a chi-square consistency test and a
  Birge-ratio inflation when they disagree. Leave-one-out predictions are reported.
* **Depth needs a focal correction.** Metric depth overestimated scale by 73% and 97% on
  the two first rooms. That is the field-of-view mismatch with the model's 60-degree
  training camera (tan 45 / tan 30 = 1.73). Correcting by the estimated focal length
  brings it to within 5-10% of the door-based scale.
* **Light.** Window centroid and floor shading gradient give an azimuth, plus a
  hard-shadow flag from sun patches. This is coarse and labelled with a confidence.

## 2. Placement planning (pure geometry)

* Products have real dimensions plus simple silhouette parts (boxes and cylinders), see
  `configs/products.yaml`. A product is posed on the floor plane, aligned to the room
  axes, and projected; perspective foreshortening is exact for the modelled shape.
* A 2 cm top-down floor map marks each cell as free, occupied, behind a wall or not
  visible, by projecting it into the segmentation. Walls are fitted from the free/wall
  boundary; against-wall products snap their back to the wall with a 2 cm gap.
* A placement is rejected if it leaves the visible floor, collides with furniture, goes
  through a wall, blocks a door (less than 60 cm of floor clearance), is cut by the frame
  or would be too small to verify. Occluded parts are cut from the edit mask with
  per-pixel ray-box depth. Rugs may lie under furniture.
* A Monte Carlo over the camera samples and the camera-height sigma gives the target
  pixel size with an error bar. This bounds what any verification can claim.

## 3. Generation

* `generate_edit(image, mask, prompt, refs) -> EditResult` hides the backend. The
  backend used is GPT Image 2 through the Codex CLI built-in `image_gen` tool; a mock
  backend runs the full pipeline offline for tests. Every call is cached by a hash of all
  its inputs and logged in `runs/gen/.../request.json`.
* The built-in tool takes no mask, so the plan reaches the model as a guide image (the
  planned box as a magenta wireframe) plus a fixed prompt template with the real size,
  camera height and pitch, light direction and materials (`generation/prompts.py`).
* GPT Image re-renders the whole frame, so the output is aligned to the original
  (ECC affine), colour-matched and composited. The composite mask is the planned edit
  region **plus whatever actually changed around it**: compositing with the planned mask
  alone would clip an oversized object and make the scale look right by construction.

## 4. Verification

* **Locate.** SAM 2 with a box prompt around the planned region, restricted to pixels
  that changed. For the prompt-only baseline, the box is the largest changed blob.
* **Measure.**
  * Lamps: single-view metrology along vertical lines from the floor contact to the top.
  * Sofas, chairs, shelves, plants: the highest object point above the floor, from metric
    depth of the output aligned to the scene scale on unchanged pixels. Height is
    insensitive to depth error for near-horizontal rays.
  * Rugs: back-projected onto the floor plane and measured along their axes.
  * On the lamps and shelves the two height methods agree within 1-3%.
* **Loop.** If the size is off by more than 7%, the case is regenerated with a corrective
  prompt that states the measured error, up to 3 attempts. Variant C's first attempt is
  the same cached call as variant B.

## Evaluation

Each of the 11 placements accepted by the planner (`configs/eval_cases.yaml`) runs three
ways:
* **A:** a plain prompt with the size and location in words;
* **B:** the guided generation, one attempt;
* **C:** B plus the verification loop.

All three are measured by the same code.

## Known limitations

* **No VLM judge.** The Gemini judge (binary checks for product identity, style,
  perspective, light and shadow, floor contact, artifacts) and its calibration against
  hand labels were not run: no Gemini API key was available. The verdicts are geometric
  only.
* **C's pass rate is partly by construction.** C retries until the geometric check
  passes, so its pass rate on that same check is optimistic. The independent evidence is
  the scale error itself, but it uses the same measurement code. A second, independent
  measurement (or human labels) is the next step.
* **Absolute scale rests on priors.** Door heights (plus or minus 5 cm) and ceiling
  heights are assumptions. The camera-height sigma is 2-5% per room, so in the bedroom
  (about 5%) the 7% verdicts are marginal.
* **Measurement limits.**
  * Height from depth uses the 98th percentile of object points; thin or very
    low-contrast objects (a grey rug on a beige carpet) can be under-segmented.
  * Light estimation is coarse; the shadow region assumes a 40-degree sun elevation.
  * Walls must be axis-aligned; floor hidden behind furniture is treated as occupied.
* **Small eval set.** 11 cases in 3 rooms (living rooms and a bedroom, no office). No
  per-call price is reported by the Codex sign-in, so cost is reported as time and tokens.
