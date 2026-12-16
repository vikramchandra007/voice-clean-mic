# Fine-tuning Voice's model (DeepFilterNet3-LL)

Verified pipeline (2026-11-22):

1. `import_ll.py <export_dir> out.pt` loads the shipped ONNX weights (models/DeepFilterNet3_ll_onnx.tar.gz,
   extracted) into DeepFilterNet's PyTorch model. Check: all sub-network outputs match ONNX Runtime to ~1e-6.
2. `e2e_check.py` runs the whole chain (libdf features -> PyTorch -> libdf synthesis) and compares it with
   Voice's Rust output: 125.6 dB agreement (identical).
3. `train_ll.py` fine-tunes with DeepFilterNet's own loss from the model's config.ini, frozen BatchNorm
   (identity, so it folds back exactly), an L2 pull to the original weights, quiet-voice levels and mouth/desk
   events placed next to words. `prep_data.py` resamples ESC-50 clips to 48 kHz first.
4. `export_ll.py <export_dir> weights.pt model.tar.gz` writes weights back into the same ONNX graphs.
   Round trip with unchanged weights: 0 difference in every tensor, and 0.0 sample difference through
   `voice-bench` with `VOICE_MODEL_FILE=model.tar.gz`.
5. Evaluate with `tools/score_candidate.py` (blind 320 mixes), `tools/vb_eval.py` (VB_CANDIDATES=...),
   `tools/onset_check.py` (word starts). Ship only if nothing gets worse.

Environment: an existing PyTorch + CUDA Python environment (used read-only), plus
`pip install --target <pkgs> --no-deps onnx ml_dtypes deepfilternet DeepFilterLib loguru win32_setctime
colorama onnxruntime flatbuffers coloredlogs humanfriendly sympy mpmath packaging`, and
`PYTHONPATH=stubs;<pkgs>` (stubs/ replaces torchaudio, which DeepFilterNet imports but this does not need).
