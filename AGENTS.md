# Local experiment setup

- User assigned physical GPU 2 to PTI2V on 2026-12-04.
- VideoREPA now uses GPU0 only (2026-12-04 override); keep that job intact.
- GPU3 was explicitly released by the user; do not allocate it automatically.
- Use an isolated PTI2V environment; do not modify VideoREPA environments.
- Clone source: https://github.com/SKKUJMLim/PTI2V, main at e9c2aa9.
- Initial local changes only select GPU 2 by default; no method changes.
- Isolated .venv and pinned ModelScope weights installed. CPU5 tests, real
  V-JEPA2 integration, and native2-frame baseline/zero/guidance validation
  passed. Full16-frame quality evaluation has not been performed.

# Official baseline and physical guidance (2026-12-04)

- User requests official CVPR2024 TI2V-Zero baseline plus current normalized
  ST-JEPA-SCORE; ignore previous research modifications in the legacy files.
- New entrypoint: scripts/compare_ti2v.py. Only import pti2v_baseline and
  pti2v_physics; preserve root legacy modules and energy/jepa_score.py.
- Baseline source pinned at merlresearch/TI2V-Zero 4a89bef; native model and
  sampling equations retained, frontend registry bypassed. Modern isolated
  .venv uses PyTorch2.6 for V-JEPA2; original requirements.txt remains intact.
- Official demo defaults: DDIM10,resample_iter4,CFG9,16frames,256px,seed42.
- Guidance on final DDIM call per outer step, indices5..9 at10steps or
  [25,30,35,40,45] at50steps. Five updates PER NEW FRAME,75per16-frameclip.
- Frozen15 actual RGB context frames; optimize only newly predicted clean
  frame latent, magnitude1% of that editable latent RMS. No denoiser backward.
- Reuse byte-identical VideoREPA normalized ST scorer:K8,RMS.01,epsilon1e-6,
  seeds20261203(primary) and20261204(final scoring only),FP32/FP64 Gram.
- No physical improvement claim from energy or pixel changes. Actual
  checkpoint validation status in validation_report.json; PC/SA not included.

- Native validation completed: runs/native_validation,2frames,seed42. Baseline
  andzero outputs/RNG exact; physical guidance5updates [5..9],1%editableRMS,
  initial frame and random stream preserved. Baseline9.46sec,guided107.68sec
  for one NEW frame, not16-frame generation. Comparison MP4/sheet/player saved.
  No PC/SA or physical-quality claim. VAE loader compatibility failure retained
  in runs/native_validation.loader_failure; explicit checkpoint deserialization
  fixed loader without altering vendored native model/sampling source.
