# Minimal Release: Knee Fake Detector (Training + Model)

This package contains only:
- core training/evaluation code
- one trained model checkpoint (primary zero-shot model)
- environment files and exact run commands
- minimal configs needed to run train/evaluate

## Included model
- `trained_model/primary_zero_shot/best.pt`
- run tag: `local_roi_cutoutcrop_pseudofake_p10_smallpatch_softblend_seed13`

## Quick start
1. Create/activate Python environment.
2. Install deps:
   - `pip install -r environment/requirements_minimal.txt`
3. Edit `configs/paths.yaml` for your local data/weights paths.
4. Run commands in `TRAIN_EVAL_COMMANDS.ps1`.

## Notes
- This is a research-only release.
- Local real radiographs are not included (privacy restrictions).
- The local-fake pool had 6 adjudicated near-duplicate candidates excluded in evaluation/public data release.
