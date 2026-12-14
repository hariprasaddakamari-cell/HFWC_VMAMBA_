# Waste Studio with Gemini chat

Edit api_keys.env beside app.py in VS Code. Set GEMINI_API_KEY to your Google Gemini key and leave ACTIVE_KEY=1. Optionally enter GEMINI_API_KEY_2 and set ACTIVE_KEY=2 to use it. Save changes. The next chat or recommendation request reads the selected key. Leave GEMINI_MODEL empty for the project default or set an available Gemini model name. A blank key uses the corresponding server environment variable.

Run START_WINDOWS.bat. Use only the local app URL it opens. Do not serve the project folder with Live Server or publish api_keys.env. Remove secrets before sharing the project. The included key file is blank.

Choose Ask AI in the lower right. Each message sends text, up to ten previous turns and a short summary of the latest result to Google Gemini. With photo inspection enabled, selected images are sent to Gemini during analysis. Follow-up chat uses the resulting text report. Changing photos or analyzing again clears the chat. Classification works offline after dependency setup. Gemini requires internet and a valid key.

# Launch with START_WINDOWS.bat and use the browser tab it opens. This full package includes 6,792 photos and all model weights.

# HFWC V-Mamba | 14-class waste classifier

Extract the entire ZIP. On Windows with Python 3.11 installed, run START_WINDOWS.bat and open http://127.0.0.1:8000 after startup. The first install needs internet. Three baseline checkpoints are included. Training is optional. No Gemini key is included or needed for classification.

## 1. Windows setup (PowerShell)

Use Python 3.10–3.12 recommended. Open this folder in Antigravity or VS Code and open its terminal. Run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests/smoke.py
```

If Python 3.11 is unavailable use an installed supported Python version instead. On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` in place of the Windows executable. For CUDA, install the PyTorch build appropriate to your GPU and driver from https://pytorch.org/get-started/locally/. CPU also works with the compact defaults.

## 2. Included data

The 6,792 images under dataset/raw are arranged in 14 folders. Thirteen classes have 500 each (350 training, 75 validation, 75 test). Hazardous has 292 (206 training, 43 validation, 43 test). Total split 4756, 1018, 1018. See dataset/sources.csv for provenance, dataset/SOURCES.txt for credits and weights/split.json for the actual partition.

Classes are batteries, biological, cardboard, ceramic, clothes, e-waste, glass, hazardous, medical_waste, metal, paper, plastic, trash and wood. Hazardous covers paints and pesticides only. Batteries are a separate class. Ceramic images are construction textures. Glass combines brown, green and white glass. The model cannot establish safety or contamination. Images from the same source or object can look similar across splits. Treat results as initial experiments and validate on independent photos.

## 3. Train all three models

Included CPU run used --model all --epochs 7 --size 48 --width 8 --batch 64 --warm-start. Training again overwrites weights unless you use --output with a different directory. Example smoke run:

```powershell
.\.venv\Scripts\python.exe train.py --model all --epochs 1 --size 64 --batch 8 --warm-start
```

A longer experiment (start small, adjust for memory):

```powershell
.\.venv\Scripts\python.exe train.py --model all --epochs 10 --size 96 --batch 8 --warm-start
```

The `all` option trains HFWC-inspired, VMamba-inspired and hybrid sequentially on the same split. `--warm-start` loads both best standalone backbone checkpoints into the hybrid, removes their independent classifiers and fine-tunes the whole hybrid. Omit it to train all independently from scratch. Individual runs: `--model hfwc`, `--model vmamba`, `--model hybrid`. If using `--model hybrid --warm-start`, both standalone checkpoints must already exist with matching configuration. `--data` accepts a different raw folder path. `--output` defaults to `weights`; use default for the frontend or copy trusted checkpoints there. CPU/GPU auto detection; no GPU benchmark is implied.

Included outputs:

- `weights/hfwc.pt`, `vmamba.pt`, `hybrid.pt`: best validation-accuracy checkpoints with class names and architecture configuration.
- `weights/split.json`: split manifest.
- `weights/*_metrics.json`: actual epoch loss/accuracy, test accuracy, macro F1 and confusion matrix. Do not tune hyperparameters on test results.

The split is reproducible for the same files, seed and folder names. If you add or rename classes, retrain all models. Never load untrusted checkpoint files.

## 4. Launch the frontend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser. Select the classifier and upload front/back/left/right/top/bottom pictures of the **same** object. At least one photo is required. Drag the 3D photo cube or select a face. Each face displays the actual uploaded photo and, after user assessment, its reported severity. Missing views remain unknown. Predictions from available views are averaged before selecting the class. The UI reports uncalibrated softmax confidence, not certainty. Without a checkpoint, a manual material label can be entered and Gemini will not identify the image. No trained-model prediction or confidence is fabricated.

### Optional Gemini text-only recommendations

Alternatively, leave the key fields blank and set environment variables before starting the server. Create a Gemini API key at https://aistudio.google.com/apikey. The default model is gemini-3.1-flash-lite; select another supported text/JSON model through GEMINI_MODEL if necessary.

```powershell
$env:GEMINI_API_KEY = 'YOUR_API_KEY'
$env:GEMINI_MODEL = 'gemini-3.1-flash-lite'
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

With photo inspection switched off, this uses the Google Gemini Developer REST generateContent API in JSON mode with a single text part, via standard-library HTTP. Images, image bytes, image URLs and filenames are not sent to Gemini. The application sends only the material category, independent and resultant model predictions/scores, uploaded and missing view names, user-reported surface conditions, preferences and previous recommendation titles. API use is subject to quota and possible charges. Text is sent to Google; avoid sensitive text and keep your key private. Live Gemini access has not been tested here.

In manual mode, for each uploaded photo, select the condition if known (intact, slight, moderate, severe, extreme), otherwise leave it unknown. The three classifiers are not damage detectors. A future separately trained local damage model can replace this input. No Gemini response may alter the damage scores or classifier outputs. Missing or unknown views remain N/A. Without a trained checkpoint, enter a manual material label to test the recommendation pipeline; classification scores remain N/A. If damage is unknown, severe, or the material is unknown/restricted, the local safety rules provide conservative guidance instead of DIY recommendations. Without a key or on an API failure, local condition scores remain available and conservative guidance is shown. Recommendations, when eligible, contain cost, time, materials, difficulty, steps and safety. Safety is conditional, not certified. Feedback is saved locally in SQLite; history is held in the browser session. No authentication or production security is provided; run locally only.

### Inspect visible damage

Enable **Inspect photos with Gemini for damage and reuse** before **Analyze waste**. Photos are resized and re-encoded as JPEG. In the results, choose **View damaged parts and reuse method**. Numbered boxes locate reported damage when coordinates are available. Each view includes the component, defect evidence, and severity. Unclear views require better lighting or a close-up. The severity index is ordinal. Hidden/internal damage and structural integrity require independent inspection.

The reuse decision includes its reason. Conditional reuse includes a method, steps and precautions. Hazard and severe-damage restrictions suppress reuse steps. Ask AI receives the same report for follow-up questions. If Gemini fails, the app shows a warning and treats the condition as unknown. Use an image-capable Gemini model accessible to your key. tests/visual_inspection.py checks the integration with a simulated response.

## 5. Model architecture and provenance

```
Image -> HFWC-inspired backbone ----> pooled H feature -> Linear(128) --+
      -> VMamba-inspired backbone --> pooled V feature -> Linear(128) --+
                                                                        |
                                            concatenate(256) -> Linear(128)
                                            -> LayerNorm -> GELU -> Dropout
                                            -> Linear(number of categories)
```

The default HFWC branch uses convolutional token embedding, three row/column stripe-attention stages with depthwise local position features, stride-2 merge layers, then pooled-agent gather/scatter attention and a depthwise convolution. It is a compact independent approximation to HFWC-Net; it does not reproduce the full CSWin/Agent Attention implementation or LionBatch optimizer of Zhou et al. The VMamba branch implements input-dependent diagonal state recurrences with four scan directions and gating in PyTorch. It is an independently implemented **VMamba-inspired** approximation, not the official VSSM or SS2D CUDA kernel. The proposed hybrid uses pooled-vector fusion, not spatial feature-map fusion; this choice keeps the prototype light and avoids spatial shape alignment. Four stages and default width 16 are prototype choices, not original model settings. AdamW is used for all models.

For an author-faithful VMamba comparison, use your own official VMamba checkout and its dependencies. Copy `official_vmamba_factory.py.example` to `official_vmamba_factory.py`, then adapt imports and classifier layout to your checked-out revision. The factory must return `(nn.Module, feature_dimension)` with a forward that produces B x D pooled features. Run with `--official-vmamba` on every standalone and hybrid training command (and keep that factory available to the frontend). The example is illustrative, not tested with the upstream repository or CUDA. A formal HFWC-Net reproduction also requires matching original architectural hyperparameters and optimizer details.

References:
- Zhou et al., Sensors 2025, 25(10), 3241, https://doi.org/10.3390/s25103241
- Liu et al., VMamba: Visual State Space Model, NeurIPS 2024, https://github.com/MzeroMiko/VMamba

## 6. Validation and limitations

Run `tests/smoke.py` without data. It checks synthetic 14-class tensor forward/backward/optimizer, checkpoint reload and two-view inference for all three compact models, scan arithmetic, a hazard restriction, and frontend/analyze API with no checkpoint. The test uses in-memory synthetic inputs and temporary files, not a real dataset. Run it on a fresh folder without existing trained weights or API environment variables. See `TEST_RESULTS.txt` for packaging-environment checks.

The 3D visualization is a rotatable six-sided photo proxy, not a reconstructed object mesh or accurate region segmentation. It highlights entire faces, not precise damaged pixels. No real-data accuracy has been measured; the official VMamba adapter, real Gemini text calls and GPU training require local verification. This is a local academic prototype, not production software.

## 7. Visible score dashboard (added)

The frontend defaults to **Compare all available models**. After training, upload one or more views and press **Analyze waste**. The page displays:

- Each available model's prediction independently (HFWC-Net branch, VMamba branch, and hybrid).
- The average score for every waste category from each model, averaged over the uploaded views.
- The final score blends the visual classifier (75%) with the selected model average (25%).
- Per-view category score tables for each model.
- The held-out test evaluation dashboard: category-wise precision, recall, F1 and test support, plus macro-average precision/recall/F1 and resultant overall test accuracy.

The **prediction score** is a softmax model score, not a measured accuracy or a calibrated probability. The **resultant test accuracy** is computed separately from the held-out test confusion matrix after training. Macro-average F1 is the unweighted average of the per-category F1 scores. The UI intentionally labels these separately so a user does not confuse a single-image confidence score with test-set performance. No score is shown as measured if a trained checkpoint or metric report is absent.

API endpoints:

- `GET /api/status` — available checkpoints and test reports.
- `GET /api/metrics` — category-wise held-out evaluation metrics.
- `POST /api/analyze` — image prediction, per-category scores, independent model results and resultant score.

The category score table may be long for 14 or more categories and is horizontally scrollable on small screens. The per-view score tables are expanded by default so users can inspect each uploaded face independently.

## 8. Additional verification

The smoke test now checks that class probabilities sum to approximately 1, each uploaded view exposes every class score, all-model comparison returns separate HFWC/VMamba/hybrid results and a resultant average, and the metrics endpoint exposes category-wise scores and macro/resultant metrics. A separate temporary synthetic-data run exercised all three one-epoch training loops and generated metric reports; those synthetic images and checkpoints were deleted and are not included in this project.

The numbered sections below are retained from the original project notes; see the source code and tests for the current implementation.

## Partial-view and model coverage (updated)

Upload any one to six distinct views of the same object. All six sides are shown; missing images and unknown severity display N/A and are excluded from score averages. Independent scores from each of the three models remain visible, including those with incompatible category lists; only the compatible subset contributes to the resultant. Matching category lists are aligned by class name, regardless of order. The hybrid taxonomy is preferred when available.

The ordinal severity index maps intact/slight/moderate/severe/extreme to 0/25/50/75/100. The average includes only assessed surfaces; the resultant uses the worst observed surface. Neither is a measured percentage of physical damage. Missing surfaces can conceal defects; reuse remains conditional. In photo inspection mode Gemini supplies visual severity estimates for assessed views.

Three classification architectures are verified using synthetic tests: HFWC-inspired, VMamba-inspired and the proposed hybrid. The evaluation dashboard exposes each model's training and best validation accuracy, held-out test accuracy, macro precision/recall/F1 and class support when reports exist. Unsupported categories are excluded from macro averages. See TEST_RESULTS.txt for this run. The text LLM is an additional service, not a fourth trained classification model.

## Gemini offline integration test

Run `python tests/gemini_smoke.py` to test mocked text-only API success, no image transmission, damage aggregation, hazard handling and quota errors without a real key.

## Baseline limitations

Best validation hybrid checkpoint (epoch 6) achieved 65.03% accuracy on 1,018 test photos. Battery recall was 55/75 and precision was 55/95. Hazardous recall was 10/43. Do not rely on the model for safety or disposal decisions. Category definitions and the test set changed from the previous project, so scores are not directly comparable.

## Hazard screening update

The application now shows a separate paint and pesticide alert above the original 14-class results. A positive on any uploaded side or a hazardous top category blocks reuse suggestions. If screening cannot run, the app disables reuse suggestions. A negative screen cannot establish safety. Batteries, medical items and electronics have their own labels. This check cannot verify contents or identify arbitrary hazards.

The binary head uses frozen TorchVision MobileNetV3 Small ImageNet V1 features at 192 px. Training used 206 positives and 4550 other training images. Regularization and cutoff were selected on validation by maximizing F2 under a 3.5% false-positive rate cap. The 53% cutoff applies to the screening score only. See weights/screen_metrics.json and TEST_RESULTS.txt. The original classifiers are unchanged.

Before the visual matching update, default all-model mode on 1018 single test photos flagged 34 of 43 hazardous and 32 of 975 other images. Nine hazards were missed. The test set is small, previously used for baseline evaluation and not independently collected. Multiple photos may increase alerts. Never make disposal or reuse decisions solely from this system.

The included TorchScript model runs without torchvision. To reproduce training with the bundled split, install matching torch and torchvision (tested 2.6.0 and 0.21.0), run python train_screen.py followed by python fit_screen.py from this folder, then python check_screen.py. Training requires a download of the official pretrained weights. The intermediate .features files stay local. Restart the app after changing weights.

## Recognizing unfamiliar items

The included matcher uses the frozen MobileNetV3 features from hazard_screen.ts. A new linear classifier was trained on the 4,756 training photos and contributes 75% of the match score. The selected classifier or average contributes 25%. The 14 categories compete for the highest score. For the leading class, the app averages the cosine similarities of the three closest training photos using the best supported uploaded angle. Both the class score and visual similarity must pass. Otherwise the result is Others and the closest candidate is shown separately. This is an uncertainty decision, not proof of a new category. Hazard warnings remain independent.

Validation sets the similarity floor at the 14th percentile, then the score cutoff near the 21st percentile of visually supported matches, blending 30% class-specific with 70% pooled percentiles. This targets about one third rejected on validation. No daily quota is imposed. Thresholds are specific to each model and the combined mode. If two models are available the combined table is used.

The default mode got 739 correct and 14 wrong among 753 accepted single test photos, with 265 Others. The 1,018 photos all have known labels. Near duplicates and source differences could inflate performance. Additional checks rejected 476 of 500 excluded shoes (MostafaAbla Garbage Classification) and 300 of 300 outdoor scenes (Puneet Bansal Intel Image Classification, sorted seg_test JPG paths, Python random seed 42). These external probes are not included in the ZIP and are not representative of all unknown items. File sources are listed in dataset/SOURCES.txt and https://www.kaggle.com/datasets/puneet6060/intel-image-classification.

Run python evaluate_threshold.py to evaluate the bundled split. To recreate matcher.pt and thresholds.json with the supplied 48px classifiers and split, run python fit_match.py. Restart after training. Changing labels, data, or image resolution requires updating the corresponding training and evaluation configuration and rebuilding dependent weights. Run python tests/threshold.py for boundary checks.

## Live image capture

Run START_WINDOWS.bat and open http://localhost:8000 on the computer running the application. For a phone use a trusted HTTPS deployment. Open camera, grant video permission, choose the angle and capture a photo. The next empty angle is selected automatically. Select any saved angle to retake it. Switch camera is enabled when the browser lists multiple cameras. Select Done to release the camera, review the captured views, and select Analyze waste. You can also mix captured and uploaded photos. The preview stays in the browser. Only selected stills are submitted when you request analysis. Changing tabs closes the camera. If access is denied or unsupported, upload photos instead.
