# Edit configs/paths.yaml first
# Example: use your existing env
$env:KFD_RUN_TAG="local_roi_cutoutcrop_pseudofake_p10_smallpatch_softblend_seed13"
& "E:\KL Project\new_venv\Scripts\python.exe" -m knee_fake_detector.cli train --project-root .
& "E:\KL Project\new_venv\Scripts\python.exe" -m knee_fake_detector.cli evaluate --project-root .
