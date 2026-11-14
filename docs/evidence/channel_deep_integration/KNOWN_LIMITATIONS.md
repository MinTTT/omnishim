# Known limitations (source frozen during R002)

- **Caller CPU RNG is not wholly preserved.** In the current
  [encoder](<../../../src/omnishim/encoders/dino_deep.py#L324-L341>), CPDINO
  construction is inside `torch.random.fork_rng(devices=[])`, but
  `DeepRefiner(1024, 3)` construction is outside it. Refinement initialization
  therefore advances caller CPU RNG. The module/build docstrings claiming the
  entire caller RNG is untouched are inaccurate. Lead was notified and accepted
  deferring the source/docstring correction until the R002 source freeze ends.
  Every tensor is overwritten by the strict checkpoint load; all 63 G1 masks
  still exactly reproduce the reference. No randomness was found in downstream
  Omnipose reconstruction. No RNG-isolation claim is made by this integration
  report.
- Inference-only port: training-mode forward raises rather than approximating
  the research arm's stochastic layer-drop/RoPE behavior. The frozen research
  training sources are not changed or imported by the library.
- CPU regression suites deliberately set `OMNISHIM_MODEL_DIRS=''` and hide CUDA.
  23 real-weight/research-training-dependent omnishim tests skip. Real checkpoints
  were separately checked in G1, G2 and G3; this is not an all-weights GPU suite.
- G2 runs the real channel-detection/cropping method on one frame each from two
  real FOVs, not the complete time-series DT/export CLI. Three GT-box checks use
  actual channel inference but replace only cell inference with two labels per
  crop, so cell-fill filtering does not confound the geometry comparison.
- G1 exact equality is for the decoded int32 mask arrays, not independently
  serialized TIFF byte streams. Stored TIFF file hashes were verified first.
- R001's same-FOV test0/test1/test2 examples are dependent observations, not
  three independent biological replicates. No statistical inference is made.
