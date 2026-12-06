# Transformer-Based Forward Jet Vertex Tagging

Starter material for the Hadronic Final State Forum 2026 (HFSF2026) project
[Transformer-Based Forward Jet Vertex Tagging](https://hfsf2026.github.io/projects/fjvt/).
At the HL-LHC ($\langle\mu\rangle = 200$) most forward jets ($2.5 < |\eta| < 4.5$) with a few tens of GeV come from
pile-up, and beyond the tracker they cannot be tested directly for compatibility with the hard-scatter vertex.
The forward jet vertex tagger (fJVT, ATLAS, [Eur. Phys. J. C 77 (2017) 580](https://arxiv.org/abs/1705.02211))
identifies them *indirectly*, from the $p_\mathrm{T}$ balance between the forward jet and the central activity (tracks
and jets) of each pile-up vertex. The project generalises this idea with a transformer over an event-level
representation (tracks, vertices, central and forward jets) and benchmarks the hard-scatter (HS) efficiency against
the rejection of QCD and stochastic pile-up jets as a function of $p_\mathrm{T}$, $\eta$ and pile-up. These notebooks
provide the truth labels, a simplified classic fJVT and first BDT / attention baselines to start from.

## Quickstart

1. Get an [S3DF account](https://s3df.slac.stanford.edu/) with access to the ATLAS group space (contact the workshop
   organisers if you do not have access).
2. Set up the shared environment (Python 3.12, ROOT, uproot, awkward, xgboost, PyTorch, ...):
   ```bash
   source /sdf/data/atlas/g/HFSWorkshop/setup.sh
   ```
3. Install the Jupyter kernel "HFSF2026 (shared env)" (needed only once):
   ```bash
   bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh
   ```
4. Clone this repository and install the notebook output stripper (the repository is public, so notebook outputs
   must never be committed):
   ```bash
   git clone https://github.com/hfsf2026/fjvt.git && cd fjvt
   nbstripout --install
   ```
5. Open `notebooks/*.ipynb` with the **"HFSF2026 (shared env)"** kernel and run them top to bottom.
   On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand) start a *Jupyter* instance, choose
   "Custom Conda Environment..." and use the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`.
   A GPU is optional (the small models of notebook 02 train quickly on CPU); for bigger models pick a SLURM
   partition with GPUs such as `ampere`.

Useful environment variables: `HFSF_SAMPLE` (notebook 01: `ttbar` or `vbf`), `N_EVENTS` (number of events to use),
`HFSF_THREADS` (CPU threads), `HFSF_PLOT_DIR` (where `C.savefig` writes, default `./plots`, ignored by git).

## Data

All samples are on S3DF under `/sdf/data/atlas/g/HFSWorkshop/data/` (`$HFSF_DATA`); formats, units and pitfalls are
documented in [hfsf2026/datasets](https://github.com/hfsf2026/datasets) (`docs/superntuple.md`, `docs/foundation_h5.md`).

| Notebook | Sample | Path |
|---|---|---|
| 01 | SuperNtuple (event level: jets with ghost tracks, tracks with vertex links, vertices, truth jets), mc21 $t\bar{t}$, $\langle\mu\rangle \approx 200$ | `superntuple/ttbar/*.root` |
| 01 (`HFSF_SAMPLE=vbf`) | SuperNtuple VBF $H\to ZZ\to 4\nu$, 100-event test file (genuine forward HS jets) | `superntuple/vbf/ntuple.VBF.test.root` |
| 02 | Foundation H5 (jet level, events stored as consecutive rows), mc21 Pythia8 dijets JZ1-JZ6, $\langle\mu\rangle = 200$ | `foundation_h5/mc21mu200/JZ*/` |

## Notebooks

* [`notebooks/01_forward_pileup_jets.ipynb`](notebooks/01_forward_pileup_jets.ipynb): truth labels (HS, QCD,
  out-of-time and stochastic pile-up), forward-jet composition vs $p_\mathrm{T}$ and $|\eta|$, a simplified
  re-implementation of the classic fJVT (per-vertex missing $p_\mathrm{T}$ from tracks and pile-up-like central jets),
  its HS efficiency vs pile-up rejection in $2.5<|\eta|<4.0$ and $4.0<|\eta|<4.5$ (all, QCD-only, stochastic-only
  pile-up), and a comparison with the track-based $R_\mathrm{pT}$ inside the tracker.
* [`notebooks/02_bdt_and_transformer.ipynb`](notebooks/02_bdt_and_transformer.ipynb): forward-jet tagging on dijets
  with event context: a BDT on forward-jet and engineered fJVT-like context features, and a small attention model in
  which the forward jet attends over the central jets of the event; compared with `DFCommonJets_fJvt` and JVT in ROC
  curves and in rejection vs $p_\mathrm{T}$.
* `fjvt_utils.py` (imported as `U` in the notebooks): project helpers (labels, ghost-track gathering, simplified fJVT,
  $R_\mathrm{pT}$, context jets and tokens, binned rejection, plotting).
* `common.py` (imported as `C` in the notebooks and below): helpers shared by all HFSF2026 repositories. Its canonical
  copy is in [hfsf2026/datasets](https://github.com/hfsf2026/datasets), so please make improvements there.

## Conventions & pitfalls

* **Vertices at $\langle\mu\rangle = 200$**: PV0 is not always the hard-scatter vertex, while fJVT, JVT and the HS/PU labels
  assume it is: notebook 01 keeps events with `C.pv0_is_hs` (`REQUIRE_PV0_IS_HS = True`), notebook 02 jets with
  `truthHS_closestVtxRank == 0` (the low JZ slices are pile-up dominated and lose many events). The track-to-vertex
  association is imperfect too: assigning central jets to the vertex with the largest ghost-track $p_\mathrm{T}$
  (`Track_recoVtx_idx`) puts a sizeable fraction of central *HS* jets on pile-up vertices, so the fJVT jet term should
  use only pile-up-like central jets (failing JVT in the paper, low $R_\mathrm{pT}$ w.r.t. PV0 in notebook 01).
* **Labels come from truth jets, which are stored only above a threshold** (HS 5 GeV, in-time pile-up 10 GeV,
  out-of-time 15 GeV in the SuperNtuple): "stochastic" means "no truth jet above these thresholds within
  $\Delta R < 0.6$". In the foundation H5, `isJvtPU` (no hard-scatter truth jet within 0.6) mixes QCD, out-of-time and
  stochastic pile-up; use `truthInTime_dR` / `truthOutOfTime_dR` (always filled: apply the cuts yourself, e.g. 0.3 and 0.6
  as in notebook 01) to split them.
* **Inside the ITk acceptance ($|\eta| < 4.0$) "calorimeter" jet moments carry track information**: PFlow jets contain
  charged constituents matched to PV0, so e.g. `EMFrac` behaves like a JVT-type variable there. Quote performance
  separately for $2.5<|\eta|<4.0$ and $4.0<|\eta|<4.5$; the indirect (fJVT-like) approach matters most beyond the tracker.
* **Truth is for labels only**: no `Truth*` / `*truth*` field (e.g. `dzTruthHS` of the `vertices` group, or
  `Track_truthPart_idx`, whose -1 is *not* a pile-up label), no `isJvt*`, `closestVtx` or jet `isHS` flag (ttbar
  SuperNtuple) as a model input; call `C.assert_no_truth(features)` before fitting, split by event number
  (`C.split_by_event_number`) and evaluate on the test split only.
* **Dijet JZ slices are used unweighted**: the $p_\mathrm{T}$ spectrum and the HS/PU mixture are those of the chosen mix
  of slices, so compare taggers in bins (of $p_\mathrm{T}$, $|\eta|$, pile-up) rather than inclusively.
* Units: SuperNtuple GeV / mm / ps, foundation H5 MeV / mm / ns (`C.load_h5(..., gev=True)`, the default, converts the
  energies and momenta to GeV). A few tracks have unphysical TeV-PeV $p_\mathrm{T}$: in the SuperNtuple drop them with
  `C.pv_track_mask(..., max_rel_qoverp_err=0.5)` / `fjvt_utils.clean_tracks`, in the H5 clip track-based ratios such as
  `SumPtTrkPt500_PV0 / pt`.

## Next steps / ideas

* **Event-level tokens**: represent every pile-up vertex by its track and jet $p_\mathrm{T}$ sums (SuperNtuple), or give
  the attention model the `vertices` group and the tracks of the context jets, so that it can learn the
  per-vertex $p_\mathrm{T}$ balance that fJVT computes by hand (and correlations beyond it).
* **QCD vs stochastic pile-up**: benchmark both separately; fJVT targets QCD pile-up, stochastic jets need other
  information (jet shapes, timing).
* **Benchmarks from the project page**: HS efficiency and pile-up rejection vs $p_\mathrm{T}$, $\eta$, number of vertices,
  central and forward jet multiplicities, vertex recoil and angular correlations; compare with the standard fJVT.
* **Timing**: HGTD ($2.4 < |\eta| < 4.0$) track times in the SuperNtuple (`Track_time`); calorimeter jet and constituent
  times in the H5 files (which have no HGTD information).
* **Topologies**: VBF and $t\bar{t}$ (SuperNtuple) instead of dijets.
* **A strong baseline**: tune the classic fJVT (track weight $k$, number of vertices, pile-up-like requirement on the
  central jets, track-to-vertex association) before comparing new models with it.

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/fjvt/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html` files in a browser.
The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/fjvt/`.
Both were produced with the default settings of the notebooks.
They are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
