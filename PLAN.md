# Post-Merge Development Plan

Updated: 2026-12-11.

## Scope and Review Baseline

This work starts after `gec-468-ai-migrate-to-prefect` is merged into master.
Implement each task on the merged master in a focused branch and merge request.
The normal command remains `rapthor input.parset`; temporary `rapthor3`
comparison overlays do not belong in production branches.

- **Part A: missing master functionality and bug fixes.** These are identified
  gaps, verified review findings, missing regression coverage, and explicit
  compatibility decisions.
- **Part B: future improvements.** These extend or improve the resulting
  Prefect/Dask pipeline; they are not missing ports from master.

The audit compared local `master` and `origin/master`, both at `ff1f29d9`
(2026-10-08), with migration HEAD `b5884ade` (2026-10-06). Their common ancestor
is `2e21be62`. There are 64 master-only commits and 632 branch-only commits.
The review used both histories, the final trees, the previous plan and the
[upgrade guide](docs/source/upgrading.rst). Commit ancestry alone does not show
which features are missing: many master changes were reimplemented during the
migration. This is a source review, not a new scientific-equivalence run.

The 2026-10-09 follow-up checked both MR-473 reviews on
`gec-468-claude-reviews` at `33c88d86`:
[Extra](https://git.astron.nl/RD/rapthor/-/blob/33c88d86/reviews/MR-473/Claude-Opus-Extra_pre-merge-review.md)
and [Medium](https://git.astron.nl/RD/rapthor/-/blob/33c88d86/reviews/MR-473/Claude-Opus-Medium_pre-merge-review.md).
Their reviewed implementation at `2271eb89` matches the current squashed
migration checkout `3ca78508`; only the plan and review documents differ.
The tasks below reconcile both reviews with this plan, rather than importing
the review branch's expanded plan wholesale. R01–R10 and E01–E04 retain the
Extra review's IDs; R11–R16 identify additional Medium findings. E05 is folded
into P12. Evidence and limitations of the follow-up are recorded at the end.

After the merge, record its revision, dependency versions and final manual-test
findings in the merge request or a compact baseline report. Recheck Part A
against that tree and any newer master commits before implementation. Turn
remaining findings into issues with the task IDs below, a reproducer, expected
behavior and verification results. Keep large run products in ignored storage
or artifacts.

## Part A — Missing Functionality, Bug Fixes and Regression Coverage

Unchecked tasks below were outstanding at the reviewed revisions. Source hashes
refer to master unless explicitly labelled as migration commits; inspect them
with `git show <hash>`. Port behavior into the current execution owners, using
plain serializable payloads and the current output/finalizer/restart contracts.
Do not transplant old CWL workflows or merge an older migration snapshot.

Recommended order is below; IDs remain stable rather than encoding priority.
Resolve the relevant correctness items before production use of the affected
paths. Runtime and cluster work can proceed independently of scientific fixes.

| Order | Tasks | Reason / dependency |
| --- | --- | --- |
| 1 | E01, R11, R01, E02, R02, E03 | Incorrect or unexpectedly changed calibration/application; prioritize the modes actually used. |
| 2 | R12, R07, R08, E04 | Reliable restart, cancellation and reset; partial products must not be accepted as complete. |
| 3 | R04, R06, R05 | Bound monitoring cost before large runs; fix launch validation before cluster testing. Complete B1's resource controls before increasing concurrency. |
| 4 | P03, P04, P06; P09–P12 | Scientific ports/defaults and build/CI reliability. P02 follows D02; P05 follows P04. |
| 5 | R14, R15, R13, R09, R10; P07/P08 and remaining ports/decisions | Output ownership, retry behavior, less common products and diagnostics. R13 depends on R12's safe reruns. |

The test ports and small independent fixes can proceed alongside higher-priority
work. R05 is a verified configuration/coverage gap, not a newly reproduced
multi-node failure. B2 remains the longer-term cluster-service work.

### Review Findings — Scientific Correctness

#### E01. Apply combined phases once with `dde_method = single`

- [ ] **High; also present on master.**
- **Verified:** `build_image_applycal_steps()` in
  `rapthor/operations/image/plan.py` produces `fastphase,mediumphase,slowgain`
  for combined DD solutions. `image/commands.py` supplies no separate
  `applycal.mediumphase.*` settings, so DP3 uses the shared `phase000` twice.
  A DP3 probe measured 0.14 radians after two steps versus 0.07 after one.
- **Change / done when:** select steps from the selected solution product's
  soltabs, applying each once; correct tests that assert the duplicate step.
  Compare single-direction pre-application with facet application, including
  phase-only and phase-plus-amplitude products. Coordinate with E02.

#### R11. Keep DI and DD amplitude-application state separate

- [ ] **High; Medium review, DD-before-DI finding.**
- **Verified:** DI finalization in `rapthor/operations/calibrate/base.py`
  replaces `field.h5parm_filename` with the DI product. `Field.scan_h5parms()`
  scans that file alone, while imaging and DD predict use its
  `apply_amplitudes` flag for the retained DD product. A synthetic DD amplitude
  product followed by DI phases changed the flag from true to false and the
  facet soltabs to `phase000`. Master retains separate DD amplitude state.
- **Change / done when:** derive DI/DD application flags from their respective
  products, preserve them through finalization/restart, and test both mode
  orders with different soltab contents. A DD-amplitude/DI-phase run must still
  apply DD amplitudes in imaging and prediction.

#### R16. Apply prediction normalization to the predicted visibility buffer

- [x] **Done by `83f056c7`.** The predict step's own applycal substeps apply the
  normalization; `tests/execution/integration/test_predict_dp3.py` checks the
  written visibilities. SAGECal prediction cannot apply it (strict xfails,
  documented under `sagecalpredict`).

#### R01. Carry solution directions consistently into image-only cycles

- [ ] **High; image-only cycles after calibration.**
- **Verified:** `Field.update()` always updates/regroups sky models, whereas
  master preserves the solution layout for these cycles.
  `Predict._get_applycal_h5parm_filename()` rejects an earlier-cycle DD
  product (reproduced) or missing directions and continues without it. Imaging
  permits carry-forward but `_facet_skymodel_file()` selects only the previous
  cycle's sky model, which need not belong to the applied h5parm after two
  image-only cycles.
- **Change / done when:** associate applied solutions with their producing
  layout and use one explicit carry-forward contract for predict and imaging.
  Fail clearly on incompatible applied directions. Test outliers, multiple
  sectors, peeling/reweighting and two consecutive image-only cycles, including
  repeats. Preserve the separate, more permissive rules for optimizer seeds.

#### R03. Restore missing DI/normalization wiring in calibration commands

- [x] **Done by `d3f236dc` and `ba310685`.** WSClean prediction keeps the
  stand-alone applycal (`d3f236dc`). Since `ba310685` that applycal also applies
  the normalization, correcting the data rather than the model, so it now works
  for every prediction path, including `use_wsclean_predict`
  (`tests/execution/integration/test_calibrate_dp3.py`). With image-based or
  WSClean prediction the normalization h5parm keeps its single direction, which
  DP3 needs to correct the data (GEC-726).
- **Follow-up:** the applycal does not scale the weights by the square of the
  normalization (`updateweights`), so the solves weight the channels
  differently from a model scaled by it. On data with a normalization rising
  from 2 to 6 across the band and one slow-gain solution for the band, the
  amplitudes were 12% off without the weight update and matched the scaled
  model to 1.2e-7 with it. With frequency smoothing, even the updated weights
  differ where the normalization changes within the kernel: by 7.4e-5 for a
  change of 2% across a 3-channel kernel.

#### E02. Resolve the discarded medium-phase result in phase-only DD cycles

- [ ] **High scientific decision; also present on master.**
- **Verified:** the flow returns a combined phase product, but
  `Calibrate._dd_active_solution()` selects `fast_phases.h5parm` for
  `[fast_phase, medium_phase]` (reproduced). DI uses its combined result.
  Built-in early cycles use this DD sequence; the documented final product
  describes combined solves.
- **Change / done when:** decide whether both phases should be applied or the
  medium solve omitted. Align execution, final products and documentation;
  verify phase values and imaging products, not only filenames. Retain the
  initial-model-dependent phase-only cycles.

#### R02. Define per-cycle semantics for an omitted calibration strategy

- [ ] **High compatibility issue; both reviews.**
- **Verified:** a later `Field.update()` without `calibration_strategy` retains
  the preceding value (reproduced), contrary to `strategy.rst`. First-cycle
  omission selects the full four-solve DD default, whereas master resolves
  legacy defaults to fast plus medium phases. The preflight warning still
  reports a default of `None`; the upgrade guide omits this behavior change.
- **Change / done when:** choose and document per-cycle omission semantics,
  distinguish image-only carry-forward from choosing new solves, and test
  first/later omissions and legacy flags. Correct the warning and upgrade
  guidance before accepting a new amplitude-solve default.

#### E03. Give the built-in final step an independent strategy dictionary

- [ ] **Medium scientific/default behavior; also present on master.**
- **Verified:** `set_selfcal_strategy()` appends the last dictionary itself;
  the final and last selfcal entries are identical objects. Setting the final
  width to 4 MHz also changes the last selfcal width from 8 MHz (reproduced).
- **Change / done when:** deep-copy the final step; test independent nested
  calibration strategies and final-pass selection with equal data fractions.

### Review Findings — Recovery and Production Runtime

#### R12. Make partial-product restart checks reliable before adding retries

- [ ] **High; Medium review's restart finding.**
- **Verified:** image and mosaic compression rerun `fpack` against existing
  `.fz` outputs; a second compression returned 255. `run_concatenate_epoch()`
  rejects an existing partial MS with `overwrite=False`. Imaging preparation
  and concatenation accept directory existence as completion; an empty concat
  directory was returned as a valid output record in a probe.
- **Change / done when:** distinguish complete reusable products from partial
  outputs, using validated completion/atomic promotion or safe regeneration of
  owned outputs. Inject failures during copy/DP3/compression and after product
  creation, then restart successfully with consistent records. Never remove or
  overwrite original input MSs. R13 depends on this work.

#### R07. Stop command descendants on cancellation and bound captured output

- [ ] **High for recovery and concurrent execution.**
- **Verified:** `_run_captured_shell_command()` in `execution/shell.py` starts
  no process group and kills only its immediate process in `finally`. A child
  `sleep` survived an injected interruption in a probe (then was cleaned up).
  The runner also retains all output in `output_lines` while writing the log.
- **Change / done when:** own and terminate the command process group with a
  grace period, retain bounded diagnostic output, and test interruption of
  wrappers and descendants. Verify Prefect cancellation and worker shutdown
  separately, including MPI; a killed worker cannot rely on Python `finally`.

#### R08. Reset owned scratch workspaces and distinguish log attempts

- [ ] **Medium; Extra scratch finding plus Medium log finding.**
- **Verified:** `modifystate.run()` uses `rmtree(..., ignore_errors=True)`,
  which leaves an operation symlink intact. Interrupted shared-scratch moves
  can also leave a `.<operation>.scratch` recovery record. Aggregate
  `logs/commands.jsonl`, `logs/tasks.jsonl` and `rapthor.log` survive reset.
  The review's broader claim about `logs/<operation>/` is incorrect for normal
  directories: the existing cleanup loop removes those.
- **Change / done when:** reset owned workspace links, targets and recovery
  records together, including interrupted promotion; never follow an unowned
  link for deletion. Preserve or rotate log history with explicit attempt/run
  identity so current metrics exclude reset attempts. Test normal, staged and
  partially promoted workspaces and selective reset of later operations.

#### E04. Include repeated final cycles in reset discovery

- [ ] **Medium recovery gap; also present on master.**
- **Verified:** `modifystate.run()` enumerates only `strategy_steps`, while
  `pipeline/flow.py` can execute additional final cycles.
- **Change / done when:** discover/order executed operations beyond the initial
  strategy length; test resetting a repeated cycle and every later operation.
  Coordinate with R08 and retain earlier completed work.

#### R04. Bound artifact publication and keep monitoring failures non-fatal

- [ ] **High at production scale.**
- **Partly done by `6d881452`:** each plot is published once per run unless it
  changes, as unchanged files reuse their earlier records (keyed by path,
  modification time and size). FITS previews are published only by the task
  that makes the image, and solution plots and image diagnostics only from
  `plots/` when their operation finishes.
- **Verified:** `_run_operation()` still scans the whole `plots/` tree after
  every operation. `publish_file_artifacts()` reads/encodes every new or
  changed file, sends images/PDFs as data URLs and JSON as Markdown, without
  an error boundary. Metrics publication also rereads all JSONL records each
  time.
- **Change / done when:** bound file/API volume, add a plot-publication switch,
  and warn without failing successful processing on publication errors. Test
  API failure and many-cycle publication counts; measure database size/time.
  Review streamed command-log volume before enabling durable history in B2.

#### R06. Validate Slurm intent before bootstrap rewrites the task runner

- [ ] **High for cluster launch safety; complements B1's resource budgets.**
- **Verified:** without a scheduler, a Slurm configuration starts a local
  cluster with `max_nodes` workers (default 12), then bootstrap changes the
  runner to `external_dask`, bypassing the Slurm guard. A stub-cluster probe
  confirmed the guard disappears. `local_dask_workers=0` uses `max_nodes`,
  contrary to the documented one worker. `slurm_cluster_spec()` defaults to
  `{}` instead of reading the process environment; `SLURM_NNODES=2` yielded
  12 nodes unless passed explicitly.
- **Change / done when:** reject unsupported Slurm/local combinations before
  starting workers, resolve actual allocation settings in production, and
  align worker defaults/docs. Test CLI bootstrap, environment/config
  precedence and missing schedulers; retain explicit per-node resource limits.

#### R05. Validate a shared Prefect API and MPI placement on external Dask

- [ ] **Cluster release gate; configuration/coverage gap verified by source.**
- **Verified:** the Slurm example in `running.rst` launches workers without
  Prefect API/home settings. Bootstrap's temporary settings are set in the
  launcher; the repository does not establish a reachable shared API for those
  workers. `test_slurm_execution.py` checks scheduler connectivity only.
  The Extra review reports worker-local servers and missing task records in a
  local probe; that result has not been independently repeated here.
- **Change / done when:** require/configure a reachable API and node-local
  worker state, or verify supported propagation explicitly. Run calibration,
  multi-sector and real MPI imaging on the target Slurm cluster; check all
  tasks in one API, rank placement, nested job-step behavior and resource
  exclusivity. Update launch docs/diagrams or reject unsupported combinations.
  Coordinate with B1/B2 and P12; serial MPI-wrapper tests do not close this.

### Review Findings — Output Contracts and Remaining Behavior

#### R14. Give calibration plot tasks explicit output ownership

- [ ] **Medium; Medium review's concurrent plot finding.**
- **Verified:** `collection.run_plot_solutions()` diffs a shared `*.png` glob
  before/after execution. A simulated concurrent writer was included in the
  task's records; rerunning with existing filenames returned no records.
- **Change / done when:** use disjoint task paths or an explicit output
  manifest; test overlapping solves and reruns, with each expected plot retained
  exactly once. Coordinate publication with R04.

#### R15. Restrict predict output discovery to the producing chunk

- [ ] **Medium; Medium review's predict glob finding.**
- **Verified:** `run_predict_postprocess()` uses observation-wide globs and
  ignores the chunk `infix` for DI/DD discovery. A DD chunk `_t0` probe returned
  both `_t0` and `_t1` sector directories.
- **Change / done when:** derive exact expected paths from the chunk and helper
  outputs; test multiple time chunks, DI addition, DD subtraction and peeling.
  Ensure every returned record belongs to that task, including on restart.

#### R13. Implement or retire the ineffective `prefect_retries` option

- [ ] **Medium; after R12.**
- **Verified:** config parsing and pipeline parset propagation retain the
  setting, but no flow/task configuration reads it to set `retries`.
- **Change / done when:** define which failures/tasks are safe to retry and
  wire the option there, or remove/deprecate it consistently. Test actual
  attempt counts for zero/nonzero settings, terminal failures, records and
  cleanup. Do not enable retries around unsafe partial-product handling.

#### R09. Handle empty model mosaics and document the rendering default

- [ ] **Medium; multi-sector model products.**
- **Verified:** `Mosaic._model_skymodels_for_image_name()` supplies filtered
  sky models to the default WSClean rendering path, changing the `model-pb`
  product relative to regridding unfiltered sector models.
  `combine_sector_skymodels()` raises when all supplied models are empty
  (reproduced with empty-model stubs); the upgrade guide omits the change.
- **Change / done when:** define the intended model product, handle empty
  models explicitly, compare rendered/regridded products and document the
  default. Test mixed empty/non-empty sectors and all-empty models. Do not
  change the default solely on an unmeasured performance assumption.

#### R10. Preserve or explicitly retire astrometry-offset JSON products

- [ ] **Low; product compatibility.**
- **Verified:** the image flow returns `sector_offsets`, but `Image.finalize()`
  neither copies nor excludes it from cleanup; master copies it to
  `plots/image_N`.
- **Done when:** preserve per-sector JSON with diagnostics and restart records,
  or document its deliberate removal in products/upgrading guidance. Test
  multi-sector output names and final cleanup.

### Scientific and User-Visible Behavior

#### P01. Apply the full beam during WSClean prediction

- [x] **Done by GEC-726** ("Apply the full beam to image-based models when
  requested" and "Apply the beam to the model in WSClean prediction"). WSClean
  predicts with `-apply-facet-beam` and its default `preapplied`
  normalisation, so it always applies the full beam divided by the beam
  recorded as applied to the data, as master does; master's
  `wsclean_predict_beam_interval` option is ported. `use_array_beam` affects
  DP3 only, and DP3's image-based `applybeam` now follows it. DDECal applies no
  beam to model columns or reused models, so no DP3 beam step is disabled.
  `tests/execution/integration/test_calibrate_prediction_beam.py` compares the
  predictions, also for data with the element beam applied. See L02–L04.

#### P02. Port improved WSClean model rendering and reordered-data reuse

- [x] **Done.** DP3 copies only each chunk's rows to a chunk MS, each band's
  model image is drawn once per cycle and set of channels, and WSClean
  predicts each facet over the whole band with `-channels-out`, saving the
  reordered data for the first facet and reusing them for the others in one
  worker-local directory. The bands start at WSClean's channel edges,
  floor(k·n/N), in order of frequency. The model equals the per-band
  `-channel-range` prediction bit for bit
  (`tests/execution/integration/test_calibrate_wsclean_prediction.py`).
- Both image-based paths size their model images with
  `model_image_geometry`: s = 0.4 / (max(|u|,|v|) + d|w|) from the absolute
  UVW maxima of the observations (master's `d587eec5` takes signed maxima, and
  WSClean's documented rule leaves small Gaussians wrong), 64 pixels beyond
  the farthest source, sizes that are multiples of 4 (DP3's `wgridderpredict`
  gives a wrong model otherwise) and a warning above 16384 pixels. Above that
  size the cells are no smaller than a third of the imaging cells, with a
  warning; `rapthor-cwl` (`d587eec5`) uses that limit for every image,
  without a warning. The images are centred on the phase
  centre, which both predictors assume, and the facet box covers them
  exactly. WSClean predicts with `-no-min-grid-resolution`. Against the
  component prediction, a point source 64 pixels from the image edge agrees
  to 6e-5 and 6 and 12 arcsec Gaussians to 2e-3 and 3e-3
  (`test_calibrate_prediction_beam.py`).
- Known limitation: the UVW maxima (`Observation.get_max_uvw_wavelengths` in
  `rapthor/lib/observation.py`) include flagged rows and stations, so a long
  baseline that is fully flagged makes the cells smaller and the image larger
  than the data need.
- Still to do: measure CPU, memory, scratch and elapsed time on full-size data.

#### P03. Accept observations with different station sets

- [ ] Port `4c00305d` across field, imaging and residual-product handling.
- **Gap:** `rapthor/lib/field.py` still rejects differing station lists, and
  `rapthor/execution/image/preparation.py` always concatenates prepared MSs in
  time. Master takes the station union and passes separate MSs to WSClean when
  their station sets differ.
- **Change:** build a deterministic station union, retain valid calibration
  station constraints, and allow the image payload/command path to carry a
  list of prepared MSs. Match master's disabling of residual-MS creation for
  this case, or implement a separately validated residual path. Adapt the MS
  used for normalization and all affected output/finalizer/restart records.
- **Done when:** same-station and mixed-station multi-epoch tests run through
  calibration and imaging; serial/MPI commands receive the correct inputs;
  residual requests cannot produce incomplete or misleading products. Document
  the supported observation layout and residual limitation.

#### P04. Preserve normalization metadata for supplied survey catalogs

- [ ] Port the normalization changes in `dfa7f11a` and the JSON default fix in
  `6d4df857`.
- **Gap:** `_get_survey_metadata()` in
  `rapthor/execution/image/flux_normalization.py` assigns every supplied catalog
  correction `1.0` and error `0.0`. Master recognizes known survey frequencies
  and retains their flux correction and uncertainty. The branch also omits
  `normalization_reference_frequencies` from `defaults.json`, although parsing
  and `defaults.parset` already support it.
- **Change:** preserve WENSS/VLSSr metadata for supplied survey catalogs and the
  neutral fallback for unrecognized frequencies; add the missing JSON entry.
- **Done when:** supplied and downloaded versions of the same surveys yield
  consistent normalization; tests cover known/unknown frequencies, invalid
  frequency lists and offline use. Keep the documented reference-frequency and
  already-corrected/custom-catalog semantics explicit.

#### P05. Restore a usable offline catalog-preparation workflow

- [ ] Adapt the catalog-prefetch functionality from `dfa7f11a`.
- **Gap:** master provides `fetch_skymodel.py` and an HBA preparation workflow
  which downloads TGSS, Pan-STARRS, VLSSr and WENSS catalogs before an offline
  run. The branch accepts supplied catalogs but has no equivalent preparation
  helper or workflow.
- **Change:** provide a maintained command/module that reads the MS pointing,
  downloads the requested survey/sky area on an internet-enabled machine, and
  documents how the files and normalization frequencies feed the existing
  parset options. Put domain/execution logic in the appropriate owners and any
  entry point in `pyproject.toml`; retain the Prefect architecture.
- **Done when:** a prepared example completes normalization and diagnostics
  with `allow_internet_access=False` and no survey queries from workers. Test
  pointing/radius, output paths and download failures. Per-run catalog caching
  in B3 is a separate improvement.

#### P06. Restore master's less aggressive frequency-BDA defaults

- [ ] Reconcile `a998d5f7`: `bda_frequencybase` is `5000.0` for calibration and
  imaging on master, but remains `20000.0` in both branch defaults.
- **Change:** adopt `5000.0` in `defaults.parset`, `defaults.json`, documentation
  and expected-default templates, unless scientific review explicitly chooses
  and documents a different value. Keep the time-BDA default unchanged.
- **Done when:** parsing and command tests agree on the default; representative
  calibration/imaging runs record smearing, flux/RMS, memory and runtime
  effects. Explicit user overrides and frequency-only BDA must still work.

### Logging and Failure Diagnosis

#### P07. Eliminate duplicate console records and ANSI codes in file logs

- [ ] Adapt `fda65c8a` in `rapthor/_logging.py`.
- **Gap:** the branch still adds a console handler alongside existing handlers
  and wraps file-handler emission in ANSI coloring. The coloring wrapper also
  mutates the shared log record.
- **Change:** make Rapthor's logging setup idempotent and keep color confined to
  console formatting. Account for Prefect's handlers when adapting master's
  root-handler cleanup. Include the Medium review's related gaps: remove
  import-time `logging.basicConfig()` from `execution/image/restoration.py`,
  and durably retain Python helper logs from separate Dask worker processes.
  Workers currently install an API bridge, not the launcher's file handler;
  bootstrap removes the temporary Prefect home after a standalone run.
- **Done when:** repeated setup and Prefect execution emit each Rapthor message
  once to its intended console/file destination; file logs contain no ANSI
  codes and retain the module logger names. Verify worker Python diagnostics
  survive API shutdown in durable task/operation logs, without relying on
  inherited handlers or concurrent writes to a shared file. Shell output logs
  already exist and are a separate path.

#### P08. Put the task log and failure cause in the surfaced exception

- [ ] Preserve the user-facing failure context introduced by `aabe35f2`.
- **Gap:** `rapthor/execution/shell.py` already records task output and raises
  `ShellCommandError` with the command and return code. The exception does not
  identify its output log or include the tool's diagnostic; master surfaces
  those diagnostics via its old workflow-log parser.
- **Change:** attach the relevant task-log path and a bounded useful output
  excerpt to failures in the current shell/flow path. Preserve the original
  exception and task/operation context across Prefect/Dask boundaries.
- **Done when:** a failing DP3/WSClean fixture surfaces its cause, exit code and
  readable log path through the CLI and leaves the full log available. Reuse
  the existing failed-command tests; CWL log parsing is no longer needed.

### Builds, Packaging and CI

#### P09. Fix Ubuntu 24.04 APT source rewriting in all image stages

- [ ] Port the applicable build fixes from `a39e517b` and `d1fd7249`.
- **Gap:** `Docker/Dockerfile` and `ci/ubuntu_24_04-base` still rewrite
  `/etc/apt/sources.list`; master uses
  `/etc/apt/sources.list.d/ubuntu.sources` and also handles runtime stages.
- **Done when:** builder and runtime stages build using the intended mirror;
  CI and dev-container targets still use Ubuntu 24.04. The reverted Ubuntu
  26.04 default is not part of this port.

#### P10. Align the standalone image's NumPy build and runtime

- [ ] Complete the ABI fix from `7eb0b03f` in `Docker/Dockerfile`.
- **Gap:** the standalone build still installs `numpy<2`; the branch's CI image
  uses NumPy 2 and has additional Boost.NumPy/PyBDSF compatibility work.
- **Change:** align the standalone build/runtime dependency policy with the
  supported CI image, retaining the migration's compiled-extension fixes.
- **Done when:** NumPy, PyBDSF and python-casacore import in the final standalone
  and CI images and a small image/source-finding run succeeds. Checking only
  the builder image is insufficient. Also replace the two `np.NaN` uses in
  `execution/predict/sector_model_subtraction.py` and test the compression
  helper path, or deliberately retire it. NumPy 2.4.6 lacks that attribute
  (verified); current pipeline callers do not enable this helper's
  `use_compression`, so the Medium finding is latent, not a normal-run crash.

#### P11. Update package metadata and the compiled test environment

- [ ] Adapt `a39e517b` and `583dc808` in `pyproject.toml`.
- **Gap:** the branch advertises Python >=3.9 and tests 3.9–3.13; master declares
  >=3.10 and tests 3.10–3.14. The SPDX license expression, `license-files`,
  `setuptools>=77`, integration `EVERYBEAM_DATADIR` passthrough and master's
  `sitepackages = true` test configuration are also absent.
- **Change:** align the supported/tested Python policy after checking the
  Prefect dependency stack; adopt the metadata and beam-data environment fixes.
  Decide explicitly how tox obtains compatible compiled astronomy libraries
  before applying `sitepackages` to the migration's environments.
- **Done when:** package metadata builds, the declared Python environments can
  import/run the supported stack, and integration tests locate EveryBeam data.
  Preserve isolated Prefect state/run roots. `lsmtool>=1.9.0` is already present
  and needs no port.

#### P12. Restore Astron/SKA CI support and bounded, balanced test execution

- [ ] Adapt `be6642f8`, `3e352b73` and `c3fac822` to the Prefect test suites.
- **Gap:** master has common/Astron/SKA CI files and mirror runner/finalizer
  setup. The branch has a single CI file, uses `-n auto`, lacks stored duration
  balancing, and retains fixed six-CPU integration settings.
- **Change:** port the site configuration and cap unit workers to the runner's
  allocation (master uses eight to avoid OOM). Keep field and Prefect-server
  tests serial. Reproduce the mirror's multiprocessing socket-path fix with
  a tested Python >=3.13.7 integration environment; master uses `tox-uv` with
  managed Python 3.13. Keep short temporary paths and isolated state per shard.
  Regenerate durations for current tests, use `--durations-path` and
  `--splitting-algorithm least_duration`, and choose four/eight shards from
  measured times. Cap integration CPU requests with the equivalent of
  `min(cpu_limit, misc.nproc())`, including dependent thread/gridding settings.
- **Done when:** both site configurations validate and run unit, integration,
  documentation and finalizer jobs; collected tests are assigned once across
  shards, and small CPU allocations do not request more cores than available.
- [ ] **Review E05:** mark the two WSClean restoration tests in
  `tests/execution/test_image_restoration.py` as integration tests (or move
  them to that lane). They call the real tool and have no integration marker;
  the collection hook only adds Prefect markers. Verify non-integration
  selection excludes both and the integration lane still executes them.

#### P13. Add the Docker dependency-version inspection helper

- [ ] Port `f75dfe53`: `Docker/extract_version_hashes.sh`, its tests and usage
  documentation. None is present on the branch.
- **Change:** expose the image's existing `nl.astron.rapthor.*.version` labels
  as `NAME_COMMIT=value` assignments. Place the tests in the current test layout
  rather than reviving the retired scripts package.
- **Done when:** a fake Docker executable tests matching/missing labels,
  hyphenated names, values containing `=`, and inspection failures (including
  partial output); the documented invocation works on a built image.

### Missing Regression Tests and Documentation Corrections

#### P14. Verify facet-RMS diagnostics through a real pipeline run

- [ ] Adapt `eb1b6f2f`'s `test_sector_diagnostics.py` scenario.
- **Gap:** facet-RMS calculation and unit coverage exist, but the branch lacks
  master's end-to-end assertion on the saved `facets_rms` JSON.
- **Done when:** an integration run verifies each expected facet's flat-noise
  and beam-corrected mean, median, standard deviation, minimum and maximum in
  the final diagnostics product. Preserve the existing out-of-image-facet fix.

#### P15. Restore the parallel-gridding integration matrix

- [ ] Adapt `38abdb92`'s `test_wsclean_parallel_gridding.py`.
- **Gap:** operation/command coverage exists, but the real-tool matrix for task
  counts 1/2, full/single DDE modes and serial/MPI-wrapper routing is absent.
- **Done when:** tests inspect executed commands via `commands.jsonl` and verify
  output products. Master's wrapper calls serial WSClean; this checks routing,
  while real multi-node MPI validation remains B2. Respect P12's CPU limits.

#### P16. Reset flags and weights in the synthetic normalization MS

- [ ] Port the fixture correction from `da442dfc` to
  `tests/integration/conftest.py:ms_for_normalisation`.
- **Gap:** the fixture replaces UVW and DATA but inherits flags and weights from
  the seed MS, although it now represents a different synthetic observation.
- **Change:** initialize `FLAG`/`FLAG_ROW` to false and
  `WEIGHT`/`WEIGHT_SPECTRUM` to one before predicting the synthetic sources.
- **Done when:** fixture checks and normalization integration tests establish
  the intended unflagged signal and unit weights without changing the seed MS.

#### P17. Port remaining applicable documentation fixes

- [ ] Apply the remaining relevant parts of `ff1f29d9`.
- **Gap:** `docs/source/preparation.rst` still says initial DI calibration must
  be in `DATA`, instead of the column selected by `data_colname`.
  `Sector.set_imaging_parameters()` in `rapthor/lib/sector.py` also lacks the
  literal-block markup added on master for its expected dictionary keys.
- **Done when:** these corrections are present and the Sphinx build verifies
  the affected pages. Most of master's API/glossary/strategy corrections are
  already covered by the rewritten migration docs; retain their Prefect paths,
  solution semantics and legacy-option rules when reconciling text.

### Compatibility Decisions and Existing Limitations

These items need an explicit result before they can be closed. A missing code
fragment alone does not establish a regression in these cases.

- [ ] **D01 — Supported solve combinations (`0ebc0690`).** Master validates
  mode/solve names more permissively; the branch's
  `rapthor/lib/strategy.py:_validate_calibrate_strategy` allows only specific
  sequences. Inventory required master workflows currently rejected (for
  example DI `medium_phase` alone and DD `full_jones`). Establish which actually
  execute correctly on master, then port each required sequence with ordered
  solve, application, seeding and product tests, or document the deliberate
  restriction in the upgrade guide. Do not infer support from parsing alone.
- [ ] **D02 — Named facet-region formats (`d90786e8`).** Master writes separate
  point-labelled and polygon-labelled DS9 files; the branch shares one helper
  in `rapthor/execution/regions.py`. Test multiple named facets with the
  supported DP3/WSClean/LSMTool versions. Add separate formats and payload paths
  only where needed, and verify selected facets match model columns and h5parm
  directions. Resolve alongside P02.
- [ ] **D03 — SageCal/libdirac source compatibility.** Master's
  `Docker/fetch_commit_hashes.sh` pins
  `33d21c45000bf13e5e29077ba3413405c42c503f` for its GLib-free build; the branch
  resolves upstream `HEAD` after migration commit `310fbb04`. Build and test the
  intended source tuple before deciding whether to restore the pin. Keep the
  resolver, standalone build defaults, labels and build-cache key consistent.
- [ ] **D04 — SKA-Low configuration compatibility (Extra review).** Master
  ships `rapthor/settings/defaults_skalow.parset`; the migration removes it.
  The master file references an absent `custom_ska_low.py`, so restoring it
  unchanged is not a verified working port. Decide whether the supported
  replacement is an in-repository preset/example or the ICAL configuration,
  document migration and exercise its parsing/required options. Coordinate
  with B4's broader SKA-Low scientific coverage; that coverage alone does not
  resolve the removed configuration interface.
- [x] **D05 — Use BDA in the solves with image-based prediction (Medium review).**
  **Done by GEC-726** ("Use BDA in the calibration with image-based
  prediction"), with DP3 master (`31211497` keeps the seeds of BDA solves).
  `bdaavg` comes after `predict`, `applybeam` and `applycal` on the DP3 path
  and after `applycal` on the WSClean path. The payload builder rejects BDA
  with DD intervals on these paths. `test_calibrate_dp3.py` checks that BDA
  solves keep their seeds and that the WSClean-path solves chain through the
  averaged model columns. The notes below are the state before it.
  `Parset.__check_and_adjust()` and `build_calibration_dp3_steps()` disable
  time and frequency BDA for both image-based prediction methods; master
  averages the data before the WSClean prediction but then drops the DI
  corrections. The warning names the option, and the parset, prediction and
  upgrading docs describe the restriction and its cost.
  - **Blocker:** DDECal ignores `solveN.initialsolutions` on BDA data in DP3
    6.6 and in the older development build in the test container (6.6-136).
    A WSClean-path solve seeded with the true phases and one iteration leaves
    0.64 rad of phase error with BDA, as without seeds, and 1e-7 without BDA.
    DP3 master fixes this ("Allow initial solutions in ddecal when BDA is
    enabled", December 2026). DP3 is not pinned: the Dockerfiles default to
    master and CI builds the DP3 head, so fresh images have the fix. The
    component path already uses BDA by default, so with older builds its seeds
    from earlier cycles are lost too. The WSClean path no longer seeds the
    solves at all (see L06).
  - **Checked with that DP3:** BDAAverager averages every data buffer,
    including the `extradatacolumns` model columns and the `predict.*`
    buffers, with the weights and flags of the data. BDA DDECal reuses and
    keeps the model like DDECal, and applies the solutions to the kept model
    for scalar, diagonal and full-Jones solves. It supports `datause`, the
    smoothness and antenna constraints and one solution per direction. DD
    intervals must stay off: DDECal refuses to correct a kept model with them,
    and BDA DDECal would apply the wrong sub-solutions to it without an error.
    On the WSClean path, `[bdaavg,solve1,solve2]` matches the solves without
    BDA to 2e-5 rad on noiseless data. BDA DDECal rejects BDA rows longer than
    the solution interval, which `bda_maxinterval` prevents.
  - **To enable it:** with a DP3 that has the fix, put `bdaavg` after the
    stand-alone applycal on the WSClean path, and after `predict`,
    `applybeam` and `applycal` on the DP3 path, so that the corrections are
    applied before averaging. Test that seeds are used and that the BDA
    solutions match the solutions without BDA. Coordinate with P06.
- [ ] **L01 — Shared-facet I/O limits (existing limitation).**
  `tests/integration/test_shared_facet_rw.py` now runs the enabled case with
  three facets and passes with serial WSClean 3.7; the earlier abort did not
  reproduce. The test images data with frequency BDA, which WSClean shares
  facet I/O for since November 2026 (MERL-315); earlier versions stop with
  "Can't use bulk inversion with BDA yet". Still to do: run the enabled case
  with `wsclean-mp`.
- [ ] **L02 — Full-beam DP3 prediction of single-MS epochs.** With
  `use_array_beam = False`, DP3 predicts the full beam and assumes that no beam
  remains applied to the data, but only `concat_freq_command` undoes the input
  beam. Since `18c40e35`, the Concatenate operation also writes a single-MS
  epoch with it when the full beam is used, but only when another epoch has
  more than one MS. When every epoch is a single MS, as in a run on one MS,
  the epochs keep their applied element beam, so the model is wrong for them.
  Branch `gec-616-full-beam-input-beam` addresses this. WSClean prediction is
  not affected, since it divides by the recorded applied beam.
- [ ] **L03 — Beam evaluation times differ.** WSClean evaluates the facet beam
  at the first sample of each `wsclean_predict_beam_interval`, whereas DDECal
  evaluates its beam in the middle of each 120-s `beam_interval`. For the
  1-minute test MS and a source 1.5 degrees from the phase centre, DDECal's
  beam, evaluated after the last sample, changed the model by up to 3%.
- [x] **L04 — WSClean reads the applied beam from `DATA`.** Resolved:
  WSClean predicts into a DP3 copy of each chunk, whose `DATA`
  column holds the column that the solves read. DP3 writes that column's
  applied-beam keywords to `DATA` (also `None` when it has none), which
  `tests/execution/integration/test_calibrate_wsclean_prediction.py` checks.
- [ ] **L05 — IDGCal ignores the spectral terms of the model.** IDGCal reads a
  single model image (`solve.modelimage`, as `getdata(...)[0, 0]`) and uses it
  at all frequencies, in IDG master (1.3.0-8) and at the Docker pin `afeeadae`, so
  `_idgcal_solve_command` passes only `term-0`: the sky model at the centre of
  the band of the data. The screens are therefore solved against a model
  without spectral indices. Supporting the terms needs an IDGCal change.
- [ ] **L06 — DDECal has no positions for model data columns.** DP3 gives each
  `msin.extradatacolumns` column the phase centre before it has read it from
  the MS (`MsReader` calls `InitializeColumns` before `ReadArrayInformation`),
  so the column lies at RA 0°, Dec 90°; a `modeldatacolumns` column lies at the
  phase centre. DDECal writes this position for every direction into the
  h5parm `source` table, and seeds each direction from the h5parm direction
  nearest to it. This holds in the container's DP3 (6.6-136, `2cf52e0f`) and in
  master (`463112ca`, December 2026), and neither has an option that gives a
  model column a position. Rapthor now sets the patch positions in every
  collected DD h5parm, but cannot correct DDECal's own directions: on the
  WSClean path, solves seeded with the true phases and one iteration left
  three of four directions 1.5–1.9 rad from them, against less than 1e-4 rad
  on the DP3 paths. The WSClean path therefore does not seed the DD solves. **Upstream
  need:** a way to set the direction of each model column (for example a
  `msin.extradatadirections` list, or positions read from a sky model for
  `reusemodel` and `modeldatacolumns` directions), and setting the extra
  columns' direction after the phase centre is read. With it, pass the patch
  positions and restore the seeds, checked by a real-DP3 seed test. The DP3
  image-based path is not affected: its `predict.*` directions take the
  positions in the facet region file.

### Changes Already Covered or Superseded

Keep these out of the port backlog unless the merged tree loses the behavior.
This table records source-review findings, not fresh runtime validation.

| Master change | Evidence / disposition on the migration branch |
| --- | --- |
| Balanced observation chunking (`b8312075`) | Ported by `e74be379`. The chunking methods in `rapthor/lib/observation.py` match master; lifecycle wiring and real-MS boundary tests are present. Do not reapply older GEC-629 chunking patches. |
| LSMTool release dependency/API (`70b561e5`, `9fa90768`) | `2168c1c6` sets `lsmtool>=1.9.0`; field/region helpers use `read_from_skymodel`. Remove the old plan's dependency-upgrade task. |
| Example strategies and initial-model documentation (`302714f8`, `4d62d3a8`) | The four updated custom/default calibration/imaging example files already match master. The strategy docs explain the initial-model-dependent phase-only cycles. |
| Time-ordered concatenation (`bf4608ef`), relaxed station diameter (`56a43f84`) | Present through `e7d2727a` and `d201dded`. Mixed station *sets* still need P03. |
| Facet RMS, missing/invalid regions, off-image facets (`eb1b6f2f`, `908f83c9`, `da442dfc`) | Runtime behavior exists in the image execution owner (`ffa64f6d`, `f3617f41` and subsequent fixes). Only the test/fixture gaps in P14/P16 remain. |
| Astrometry corrections (`ebe35408`) | Ported by `c0127ac6`, with subsequent error handling and survey-fallback fixes including `b5884ade`. |
| Later-cycle normalization and empty-source handling (`fc79ef7f`, `3e4eca19`) | Implemented in strategy/normalization execution and tests; `5974f354` records the catch-up. Supplied-survey metadata still needs P04. |
| Basic WSClean prediction and configurable narrow-band models (`d90786e8`, `e8867abd`, `c4dfcfd8`) | Present through `5c3c9471` and `d201dded`; end-exclusive channels fixed by `706556f6`. P02 is done; D02 remains. |
| Model-data and residual-visibility products (`971a2b25`, `17448437`) | Ported by `d51e08a2`, including current output records/finalizers. |
| Parallel gridding/shared-facet selection (`38abdb92`, `01a81e11`) and per-sector input shape (`18cf2d72`) | Current `Image` builds one gridding value per sector; builders preserve that mapping. Selection behavior was ported by `5974f354`/`d201dded`; remaining integration coverage is P15/L01. |
| Flexible strategies and image-only application (`0ebc0690`) | Present with explicit execution validation and image-only integration cases. Only the support decision D01 remains; retain documented cycle/seeding differences. |
| Imaging frequency BDA and averaging limits (`c6f4375b`, `15d4ccb0`, `3fd9e69f`) | Implemented with operation, command and integration coverage. P06 addresses the later default reduction. |
| Calibration-memory preflight/per-cycle checks (`043c15d4`) | Ported by `4fd75842`; unit/integration coverage remains. Node-wide scheduling budgets in B1 are additional work. |
| Reset with missing directories (`e25b4a6a`) | `rapthor/modifystate.py` skips absent product directories. |
| Ubuntu 24.04, libdeflate, current measures-table URL (`37f6fc06`, `0e163498`, `bc2c65a7`, `d1fd7249`) | Present. Do not restore `488f5c00`'s temporary fallback URLs superseded on master. `b27ba6e6`'s streamed download is an implementation difference; the branch uses the same URL and removes its temporary archive. Outstanding build differences are P09/P10/D03. |
| Earlier CI fixes (`c853f707`) | Test sharding/thread-environment settings and separate supplied/downloaded normalization cases are present. The old LSMTool pin is superseded; remaining CI changes are P12. |
| CWL-only fixes (`b457f49c`, `c28c9ae2`, `e8873f19`) | Duplicate CWL fields, `pickValue`/nullable outputs and staging symlinks belong to retired workflows. Prefect owns outputs and direct input paths; no CWL restoration is needed. |
| Calibration `avg` → `bdaavg` rename (`dbb8993c`) | Both versions explicitly use `bdaaverager`; this is a step-label change, not missing averaging behavior. Keep any later naming cleanup separate from ports. |
| Formatting (`f826c262`, `13e3bd8e`, `6c74e20d`, `f379cf15`), pytest/helper refactors (including `0c422261`) and obsolete DP3 `writefullresflag` removal (`b307e769`) | Covered or superseded by the new modules/tests; no wholesale test-helper or formatting port. Relevant remaining fixture/CI changes are P12/P16. |

## Part B — Future Improvements

After recording the merged baseline, enforce resource budgets before increasing
concurrency; then validate cluster deployment, profile real workloads and
extend coverage. Independent work such as a persistent Prefect service or
catalog caching can proceed alongside resource allocation. Coordinate with
Part A where a port changes the same execution path or test environment.

Use the dedicated resource and WSClean configuration branches listed in B1 as
the sources for this work. They separate these changes from the temporary CLI
overlays, which can be retired after comparison testing. Integrate the dedicated
changes onto merged master. The GEC-629 filtering/WSClean environment fixes and
newer chunking implementation are already on this branch.

### B1. Resource Allocation and Safe Concurrency

These are future improvements drawn from other development branches, separate
from the master ports in Part A. Review and integrate the existing implementations:

- `gec-618-improve-resource-allocation`: separate DP3/WSClean thread limits
  (`61157274`) and CPU/memory allocation, command-thread validation and Dask
  worker-layout checks (`7d575dac`).
- `gec-618-improve-multinode-wsclean-configuration-logic`: per-sector
  gridding/shared-facet selection based on output channels per node, the
  facets inside each sector image, node count and WSClean's actual thread
  count, and `-compound-tasks` for MPI facet imaging without sharing. The
  branch is rebased onto main and reviewed.

Reconcile the overlapping imaging changes when combining these branches. Use
the following as an acceptance checklist and implement remaining gaps in
dependency order:

1. **Define and enforce a node-wide CPU/memory budget.** Account for every Dask
   worker and external subprocess. Divide worker memory limits within the node
   allocation; giving each worker the full node limit multiplies the assumed
   capacity. Dask memory limits alone do not constrain subprocess RSS.
2. **Apply per-tool limits and schedule heavy tasks within that budget.** Extend
   the existing environment policies to DP3 solves, prediction, applycal and
   Python adapters. Make command thread flags and native thread pools agree
   with the task allocation. Preserve existing filtering caps and WSClean's
   single OpenBLAS thread per MPI rank. Keep MPI imaging exclusive within its
   allocation and make resource requests affect scheduling.
3. **Choose safe local worker defaults.** Derive worker counts from available
   cores and memory, bounded by configured allocations. Keep one Prefect
   task-engine thread per worker process. Light tasks should be able to proceed
   without allowing several heavy commands to claim the same resources.
4. **Revisit parallel gridding and shared-facet selection.** Base decisions on
   actual resources and external-tool capabilities, including MPI layouts.
   The multinode branch above does this from WSClean's task model, but its
   thresholds are not measured: benchmark shared against unshared facet I/O
   (sharing is used unless it more than halves the parallel gridders) and
   `-compound-tasks` with `wsclean-mp` on several nodes.
5. **Evaluate NUMA-aware execution with two Dask workers per node.** Review and
   link the existing work on improved WSClean resource usage, and assess DP3
   separately. On suitable hardware, bind each worker and its subprocesses to
   a distinct NUMA domain's CPUs and local memory, with thread and memory
   budgets derived from that domain's allocation. Check the actual topology;
   two workers alone do not establish memory locality. Update the proposed
   resource branch's external-Dask validation, which currently assumes one
   worker per host, to support two workers with disjoint resource allocations.
   Verify subprocess affinity and MPI rank placement, and prevent concurrent
   commands from claiming the same resources. Compare one worker per node,
   two unbound workers and two NUMA-bound workers using the same total node
   allocation and representative WSClean and DP3 workloads. Record CPU usage,
   peak memory, elapsed time, throughput and memory locality/bandwidth where
   measurable; compare scientific products and failure/restart behavior.
   Document the tested topology, Slurm/Dask launch configuration and per-tool
   results before recommending this layout or changing defaults.

Verify one-worker, multiple-worker and MPI configurations with real command
execution. Record total CPU usage, peak memory and elapsed time, and confirm
that products and failure/restart behavior remain consistent. Increase default
concurrency only when the combined workload stays within its allocation.

### B2. Cluster Deployment and Monitoring

- **Persistent Prefect service:** provide a managed Postgres-backed service for
  users who need one dashboard and durable history for independent jobs.
  Document startup, configuration and recovery. Keep isolated ephemeral state
  available for standalone runs; shared SQLite is unsuitable for the intended
  concurrent production service. R05 establishes the supported external-Dask
  API/worker configuration; R04 bounds publication volume before durable history.

Keep Ubuntu 24.04 as the supported container baseline while Ubuntu 26.04's
reported memory problems are investigated separately.

### B3. Measured Performance Improvements

First make fallback measurements trustworthy (Medium review). In
`execution/shell.py`, `_resource_usage_metrics()` uses process-wide
`RUSAGE_CHILDREN` deltas when GNU `time` is unavailable, so concurrent children
can contaminate a command's CPU/I/O figures. Its `ru_maxrss` is also a lifetime
high-water mark, even for sequential commands. Use per-child accounting where
available or label/omit unsupported metrics; test overlapping commands and a
small command after a high-memory one. The normal single-task worker policy
reduces overlap, but does not fix the lifetime memory measurement. Do this
before using fallback numbers to justify resource/performance changes.

Profile representative real-data runs before choosing changes. Re-measure
`filter_skymodel` after its environment fixes, then inspect WSClean imaging,
command resource use, I/O and task wait times. Optimize calibration plotting
only if it remains a meaningful cost on larger runs. `logs/data.jsonl`
(`4f596ad8`) records the time slots, duration and visibilities that each
calibration, prediction and imaging operation processed; with the run times
in `logs/commands.jsonl`, it gives the processing time per amount of data.

Cache reference catalogs per run to avoid repeated survey queries across
sectors and cycles. Key cached data by the query and sky coverage, reuse
supplied catalogs, and preserve offline, empty-result and fallback behavior.
Avoid unnecessary temporary-FITS round trips where profiling shows a benefit.

Benchmark WSClean multi-band and frequency-BDA workloads before extending
performance claims to them. For each optimization, record input/configuration,
revision, dependency versions, elapsed time, peak memory and product comparisons.
Use repeated runs when normal scatter could obscure the result.

#### Parallelization Investigations

These opportunities are investigations, not promised speedups. Establish the
resource controls above before increasing concurrency. Start with prediction/
solve overlap and residual/image overlap; investigate the remaining work where
profiling shows a useful benefit.

| Priority | Opportunity | Required boundary and comparison |
| --- | --- | --- |
| High | Overlap chunk prediction and calibration solving | Submit each solve against its own prepared-chunk dependency and shared prerequisites. Preserve solve order within a chunk and collect only after all chunks finish. Compare multi-chunk WSClean-prediction runs. |
| High | Overlap residual-MS creation and image post-processing | Start independent image products after WSClean completes, join residual and image records at finalization, and wait for all MS readers before cleanup. Compare residual-enabled runs. |
| Medium | Build requested Stokes cubes independently | Bound simultaneous dense allocations and reads, preserve specification order, and attach catalog dependencies only to the required cube. Compare I/Q/U/V products. |
| Medium | Run independent diagnostic checks concurrently | Give substantial photometry, astrometry and RMS work distinct outputs and plotting processes, followed by one JSON writer. Preserve offline, empty-catalog and survey-fallback behavior. |
| Medium | Compare astrometry facets concurrently | Return plain offset/statistics records and retain ordered reduction, query limits, skipped-facet handling and averaging semantics. Cache catalogs where their footprint permits. |
| Conditional | Predict the facets of a chunk concurrently | The bands are already drawn concurrently, one task each, and WSClean predicts each facet over all bands in one run. Keep a single writer per MS: concurrent facet predictions require isolated outputs and a deterministic merge; measure the additional memory and scratch costs. |
| Low | Regrid mosaic sectors concurrently | Use distinct product/sector paths and bound memory and filesystem traffic. Compare multi-sector mosaic products. |
| Low | Compress independent images or batches | Keep outputs disjoint, preserve compression semantics and measure storage throughput. |
| Low | Plot slow-gain phase and amplitude concurrently | Establish per-task PNG ownership, use independent plotting processes and preserve safe read access. Compare plots and h5parm products. |

Keep worker payloads plain and serializable. Preserve ordered self-calibration
cycles, strategy solves and writes to shared MS/h5parm products. Cleanup must
wait for every consumer. Compare products, memory, I/O and elapsed time with one
and multiple workers before adopting a concurrency change.

### B4. Coverage and Maintenance

- **Broader scientific paths:** add representative SKA-Low and screens/IDGCal
  coverage as their target environments become available. Historical
  equivalence evidence covers selected LOFAR HBA paths.
- **Multi-sector mosaic:** maintain targeted smoke/product coverage. Give it
  lower priority than common imaging unless a failure affects shared contracts.
- **Legacy strategies:** document the transition to `calibration_strategy` and
  schedule removal of the `do_slowgain_solve`/`do_fulljones_solve` translation.
  Replace deprecated flags with an actionable error after the documented
  deprecation period, and retire the compatibility-only strategy helper.
- **Module and test cleanup:** simplify large diagnostics, normalization,
  h5parm-combination and operation modules when maintenance or behavior changes
  justify it. Consolidate shared test helpers where useful. Preserve guards for
  serializable payloads, thin operation adapters, calibration semantics,
  image-only application, restart and scientific products.
  Use the GEC-486 helper work (`5f59fe87`, `6c58212b`, `14377a61`, `4cc0b732`)
  where it removes duplication; scope integration-only fixtures to integration
  tests. Current pytest conversions and repository-wide formatting already
  cover the corresponding master changes.

## Tracking and Evidence

Use one issue/merge request per focused task. Record its source commits, chosen
behavior, dependencies and verification; split a task if its parts can be
reviewed independently. Close a Part A item only when its acceptance checks pass
or a deliberate compatibility decision is recorded. Remove completed tasks as
work lands and keep new improvements in Part B.

Follow [TESTING.md](TESTING.md). Scientific, default or scheduling changes need
product comparisons against the recorded baseline. Update both applicable
defaults, parsing/domain state, operation inputs, execution payloads, validators,
commands, docs/examples and test templates together for option changes. Keep
architecture diagrams aligned with ownership and execution changes.

Manual testing supersedes the historical migration equivalence reports. The
[upgrade guide](docs/source/upgrading.rst) records intentional behavior and
output differences. Keep new verification results with the relevant issue or
merge request, without committing large Measurement Sets or raw products.

### MR-473 Follow-Up Verification (2026-10-09)

The evidence above combines source tracing with isolated probes in the prepared
dev container (Python 3.12, NumPy 2.4.6, DP3 6.6.0,
`v6.6-136-g2cf52e0f`). All generated MSs, FITS files and h5parms were temporary;
the existing test MS was read as input only. No production code was changed.

- **Real DP3 probes:** a one-time, two-channel MS selection and synthetic
  nonzero station phases reproduced E01 (0.07 to 0.14 radians). For R16,
  beam-disabled point-source prediction with constant gain amplitude 2 yielded
  ratios 1 with the current command and 4 with `usemodeldata=False`. This tests
  buffer application, not full beam/scientific equivalence or every predictor.
- **Python/helper probes:** reproduced DD amplitude-state loss, rejection of
  carried DD solutions, strategy carry-over/aliasing, the phase-only DD active
  product, missing WSClean pre-application, Slurm guard bypass/environment
  omission, partial-directory acceptance and concatenation rejection. Simulated
  overlapping writers reproduced plot and predict-record contamination; an
  unchanged image was published twice. Empty-model stubs hit the mosaic error.
- **Process/filesystem probes:** a second real `fpack` invocation returned 255;
  reset-style `rmtree` left a directory symlink; a command child survived an
  interrupted shell runner and was explicitly terminated by the probe.
- **Existing focused tests:** 69 passed, 14 deselected, one ERFA dubious-year
  warning. Command (with an isolated `RAPTHOR_TEST_RUN_ROOT`):
  `python -m pytest -q -m 'not integration and not prefect' tests/execution/test_config.py tests/execution/test_slurm.py tests/execution/test_image_preparation_helpers.py tests/execution/test_mosaic_model_rendering.py tests/execution/test_predict_flow.py -k 'not run_'`.
  Passing existing tests does not close the newly reproduced gaps.
- **Not run:** full calibration/normalization comparisons, real multi-sector
  mosaicking, remote-Dask Prefect propagation, Slurm/MPI execution, the full
  field/Prefect/integration suites, or fresh verification of every existing
  master-port task. These remain explicit acceptance work above. The earlier
  reviews' test counts and remote-worker probe are not results of this follow-up.
