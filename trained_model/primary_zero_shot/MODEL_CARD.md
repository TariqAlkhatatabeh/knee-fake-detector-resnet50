# Model Card: local_roi_cutoutcrop_pseudofake_p10_smallpatch_softblend_seed13

- role: primary_zero_shot
- architecture: ResNet50 (1-logit head)
- input: ROI-only branch, 299x299
- locked_threshold: 0.01936204917728901
- threshold_source: local_exploratory_val_real (95% specificity on selected real validation lock source)

## Key Metrics (locked threshold)
- heldout_local_mixed: AUROC=1.0000, specificity=0.9804, sensitivity=1.0000, accuracy=0.9825
- external_oai_real_only specificity: 0.5611
- external_pitt_fake_only sensitivity: 0.9847
- external_prezja_fake_only sensitivity: 0.9991
- external_oai_real_vs_pitt_fake_balanced AUROC: 0.8912
- external_oai_real_vs_prezja_fake_balanced AUROC: 0.9322

## Intended Use
- Research-only synthetic-image forensic screening for knee radiographs.

## Not Intended For
- Clinical diagnosis, treatment decision-making, or standalone patient care use.
