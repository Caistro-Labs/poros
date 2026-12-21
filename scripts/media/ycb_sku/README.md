# Exact-product image and video qualification

These scripts build a small, licensed fixture for training and evaluating a product-specific adapter. Every image and clip is camera footage of the red Cheez-It Original cracker carton, YCB object `003_cracker_box`. The carton appears in seven separate tabletop recordings. The independent clips show camera motion around the stationary object. The package includes real distractor objects from the same environment.

| Custom split | Original recordings | Stills | Clips | Upstream camera calibration |
|---|---|---:|---:|---|
| Training | 0001, 0004, 0007, 0050 | 36 | 4 | asus-uw |
| Validation | 0059 | 9 | 1 | asus-uw |
| Test | 0070, 0082 | 18 | 2 | asus-cmu |

## Rebuild or verify

Run from the directory containing these scripts. Install Pillow and NumPy, plus FFmpeg with libx264 and ffprobe. Provide an empty output directory. To rebuild from the ZIP, use `python sku/tools/build_fixture.py` with the same arguments. The reader fetches byte ranges from a pinned archive per recording, verifies member CRC-32, and retains the source PNGs for calibration. Expect about 220 MB of source members.

```bash
python build_fixture.py --cache ./ycb-source --output ./sku --archive ./poros-sku.zip
python verify.py ./sku
```

Pass `--offline` with a populated source cache to avoid downloading. The verifier decodes every clip and image, checks frame order and capture splits, and checks crop and mask dimensions. Manifest paths resolve from the fixture directory. Use `image-{train,val,test}.jsonl` and `video-{train,val,test}.jsonl` as the data inputs. Extra `-metadata.jsonl` manifests record source IDs, hashes and native crop coordinates. Training and validation use different recordings. The test uses a different documented camera calibration. These splits are specific to this fixture and differ from the official BOP/YCB challenge.

RGB stills use a square crop with 18% padding around the annotated visible target and resize to 256 px. Some cartons are partially outside frame or occluded. Every MP4 contains 49 consecutive source frames at 30 fps with the original 640 × 480 field of view. H.264 encoding introduces compression. Video metadata gives a suggested square crop around a tube estimated from every eighth segmentation mask. The per-source hashes refer to the unmodified RGB and label files.

## Score a generated pair

Freeze the prompts, sampler, seeds and independent product references before tuning. Keep source-conditioned restoration separate from pure text generation. A prompt that requires a readable front face may fail even if the output contains the right category or red packaging. Run masked and unmasked scoring independently and use blind manual transcription for legible labels. The basic scorer needs Pillow, NumPy, Tesseract and FFmpeg. CLIP scoring also needs PyTorch and Transformers. Pin the downloaded CLIP snapshot using Hugging Face Hub.

```bash
hf download openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 --local-dir ./clip
python score.py --sku ./sku --split test --predictions ./predictions.jsonl --clip ./clip
```

Each prediction contains `id`, `file`, and optionally `ocr_targets` such as `["CHEEZ-IT"]`. Paths resolve from the prediction JSONL. For `--foreground`, supply `identity_mask`, a separately obtained binary mask for the generated object. The encoder replaces background pixels in the query and references with identical gray. For a registered reference view, an independent `mask` and `reference_id` additionally enable visible-mask IoU. Unconstrained text-generated poses have no registered reference. Video scores report mean absolute adjacent RGB change and fraction of near-static pairs after sampling at 8 fps. Both camera motion and noise can produce large changes.

To use a second scene-text recognizer, install `rapidocr-onnxruntime==1.4.4` in a separate environment. Apply exactly the same recognition and normalization to predictions and reviewed controls.

```bash
python scene_text.py --controls ./sku
python scene_text.py --predictions ./predictions.jsonl
```

## Real-media controls

The retrieval controls use nine positive reference views and three distractor crops from the validation recording. The queries comprise 36 true carton views and twelve other-object crops from the four training recordings. No reference shares a recording with any query. The scorer assigns each candidate the highest cosine similarity to a positive reference minus the highest similarity to a distractor. A margin strictly above zero counts as a positive call. AUROC is the share of positive/negative pairs ranked in the correct order, with half credit for ties.

```bash
python calibrate.py --sku ./sku --cache ./ycb-source --clip ./clip > control-unmasked.json
python calibrate.py --sku ./sku --cache ./ycb-source --clip ./clip --foreground > control-foreground.json
```

| Control | Ranking AUROC | Correctly accepted | Falsely accepted |
|---|---:|---:|---:|
| Ordinary RGB crops | 0.7593 | 36 / 36 | 9 / 12 |
| Ground-truth foreground on gray | 0.9745 | 36 / 36 | 10 / 12 |

The improvement in ranking coexists with poor specificity at zero. Calibrate an operating threshold on separate recordings before using it as a pass/fail metric. Generated masks may be less accurate than the annotated control masks. The twelve negatives include other boxes, bottles and tabletop objects in clutter, and some ordinary crops retain part of the carton. Aggregate by recording for uncertainty estimates.

Four reference views have a visually verified legible CHEEZ-IT wordmark. The two validation images show the front label above an overlapping drill. The two test images show a sideways front label above a mug. Tesseract missed both validation controls. RapidOCR recovered the exact normalized token on one of four images across the four rotations, including one of the two held-out test views. The controls include the recognized words and confidences at each rotation. An OCR miss requires visual adjudication. Report the generator's results separately from these real-image controls.

The [benchmark logs](https://github.com/Caistro-Labs/poros-benchmarks/tree/main/docs/validation/media/ycb-controls) record per-image CLIP scores and verbatim RapidOCR output. Runs used PyTorch 2.10.0+cpu, Transformers 5.22.2, NumPy 2.3.5, Pillow 13.0.0 and FFmpeg 7.1.5. The independent OCR environment used RapidOCR-ONNXRuntime 1.4.4, ONNX Runtime 1.32.0 and OpenCV 5.1.0.95. Frame order and pixel-source hashes are fixed. Encoded bytes can differ across codec builds.

## Provenance and limits

The fixture samples a single physical benchmark object across independent recordings. Recording dates, commercial barcode and additional manufacturing units are unknown. It evaluates carton appearance, label rendering and camera movement across these scenes. Per-brand generalization and manipulation require additional acquisitions. Public generative model pretraining could include this object.

The full source dataset is credited to the Robotics and State Estimation Lab at the University of Washington. Keep the accompanying `YCB-Video-LICENSE.txt` and `YCB-Video-README.txt`, which include the MIT notice, upstream camera assignments and publication citation. Product marks belong to their respective owners.

- [Original PoseCNN project](https://rse-lab.cs.washington.edu/projects/posecnn/)
- [PoseCNN paper](https://arxiv.org/abs/1711.00199)
- [Pinned original-format archive and license](https://huggingface.co/datasets/Linpeng502502/YCB_Video_Dataset/tree/1d5e83b2bceb68b70629509b74adc5fbe6d46b66)

### Validate camera movement

Install `opencv-python-headless` in the scoring environment and make FFmpeg available. Supply the held-out real shoot first and the generated clip second. The scorer center-crops both videos to a common aspect ratio, tracks corners forward and backward, rejects inconsistent matches and compares the accumulated 2-D camera trajectory at common relative times. It reports track support, direction cosine, motion amplitude and trajectory error. A nearly static prediction or a clip without enough coherent tracks gets an explicit status. These measurements describe apparent camera movement. Score product identity and printed words separately.

```bash
poros media lab run wan motion -- real-test.mp4 generated-test.mp4 --controls
```
