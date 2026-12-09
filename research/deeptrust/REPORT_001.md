# Pilot 001 — controlled source-image exposure
140 completed runs (2 tasks x 5 seeds x 7 conditions x 2 architectures), 21,000 minibatch gradient calls, 70 cross-split audit fixtures x 90,000 train-test pairs = 6,300,000 pair comparisons per screening method. All probabilities finite; no failed training run. Public sklearn digits (1797 8x8 source images; 300 training and 300 fixed test images per seed) and synthetic ten-class images. All overlap experimentally injected; not a natural leakage estimate. Model input uint8 canonical pixels scaled to [0,1]. CPU PyTorch 2.10.0+cpu, Python 3.13.5, numpy 2.3.5, scipy 1.17.0, sklearn 1.8.0, Pillow 12.3.0. No validation tuning. Protocol committed before execution. Command wrapper timed out near completion; full results.json was present, parsed and verified with exactly 140 runs and 70 audit fixtures; process exit status not confirmed. No independent rerun.
Mean accuracy (5 seeds per cell):
|Task/model|clean|exact 1/3|exact 2/3|shift 1/3|shift 2/3|noise 1/3|noise 2/3|
|---|---:|---:|---:|---:|---:|---:|---:|
|Digits MLP|.914|.926667|.958|.890667|.830|.924|.944667|
|Digits CNN|.862|.871333|.907333|.854|.836|.870|.892667|
|Synthetic MLP|.952|.967333|.975333|.861333|.562667|.964667|.973333|
|Synthetic CNN|.568|.610|.659333|.482|.402|.585333|.650|
At dose 2/3 digits MLP exact gives +4.4 pp accuracy, NLL .33057 -> .25131, ECE .10762 -> .12304. Synthetic CNN exact +9.133 pp, ECE .23588 -> .31907. Shift causes decreased accuracy for all four cells; cannot attribute to leakage alone since different training transformations and replacements change distribution. Need matched augmentation of disjoint source controls. ECE binning descriptive, repeated public samples not independent cohorts. No causal inference outside protocol.
Audit against known injected source identity, 3000 positive pairs per exposure type pooled over tasks, seeds, doses. SHA256 is canonical pixel hash, NOT original file byte hash. dHash implementation matches inspected DeepForge audit.py resize and sign; pHash experimental variant, not DeepForge production feature. Different source IDs are proxy negatives, not verified semantic nonduplicates. 
|screen|exact recall|shift recall|noise recall|noise proxy precision|
|---|---:|---:|---:|---:|
|pixel SHA256|1|0|0|undefined|
|dHash4|1|0|.070333|.526185|
|dHash8|1|0|.518|.36333|
|pHash4|1|0|.131333|.901602|
|pHash8|1|0|.631333|.763710|
Clean fixtures had 181 dHash4 and 2134 dHash8 candidate pairs despite zero injected ID overlap; pHash4 29 and pHash8 409. These are nonmatching ID flags, not proven false positives in natural image identity. No patient IDs. Threshold 4/8 not optimized. Existing DeepForge audit_images capped at 5000 images, exhaustive cross-split, candidate list cap and DICOM unsupported; human review required. audit_groups only checks provided IDs. No production code change.
Next gates: matched augmentation controls, learned embeddings with retrieval review, real public datasets with reliable source IDs, multi-domain replication, seed/cluster-level uncertainty, held-out threshold calibration, compute scaling, external validation. Provisional Patterns target, no acceptance probability. Raw evidence ZIP DeepForge_DeepTrust_Pilot_001.zip 3,993,417 bytes SHA256 168f3d629f351cf8b34e1bd3040fc07aaf1ee9a0e492e5c8fbeab830b9e1f76b; 7 entries including manifest; ZIP integrity passed. Code, per-example predictions/probabilities, IDs and audits, summary, requirements, log. Raw archive not yet in repo; share with owner for ingestion. No contaminated models or weights published.