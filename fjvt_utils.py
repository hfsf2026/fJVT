"""Project-specific helpers for the HFSF2026 fJVT starter notebooks (forward pile-up jet tagging).

SuperNtuple (notebook 01)
-------------------------
truth_labels() ....... HS / QCD / out-of-time / stochastic pile-up / ambiguous label of every reco jet
ghost_values() ....... per-jet values of a per-track array for the ghost-associated tracks (common.gather)
clean_tracks() ....... track mask that drops the rare mis-measured tracks with TeV-PeV pT
leading_vertex() ..... reco vertex that contributes the largest ghost-track pT to each jet
rpt_pv0() ............ R_pT: pT fraction of a jet carried by tracks compatible with PV0
simple_fjvt() ........ simplified re-implementation of the classic fJVT (ATLAS, EPJC 77 (2017) 580)

Foundation H5 (notebook 02)
---------------------------
leading_vertex_rank() .. sum-pT^2 rank of the vertex contributing most track pT to each jet
context_rows() ......... for each forward jet, the rows of the central jets of the same event
context_tokens() ....... padded per-context-jet features (transformer input)
context_features() ..... engineered fJVT-like context features (BDT input)

Evaluation & plots
------------------
rejection_in_bins() .... background rejection at a fixed signal efficiency, threshold set in each bin
decorate() ............. ATLAS label (inside, top left) + sample label + annotation
add_headroom() ......... y range leaving the top of the axes free for labels
plot_hists() ........... normalised step histograms of several series
plot_rocs_styled() ..... common.plot_rocs with fixed colours / line styles and a "random tagger" line
"""
from __future__ import annotations

import awkward as ak
import numpy as np

import common as C

# =============================================================================
# Truth categories of reco jets (SuperNtuple)
# =============================================================================
HS, QCD, OOT, STOCH, AMBIG = 0, 1, 2, 3, 4
CATEGORY_NAMES = {HS: "Hard scatter", QCD: "QCD pile-up", OOT: "Out-of-time pile-up",
                  STOCH: "Stochastic pile-up", AMBIG: "Ambiguous"}
PILEUP = (QCD, OOT, STOCH)
# Fixed colours: HS = COLORS[0] and "all pile-up" = COLORS[1] (as in notebook 02), then the sub-categories.
PU_COLOR = C.COLORS[1]
CATEGORY_COLORS = {HS: C.COLORS[0], QCD: C.COLORS[2], STOCH: C.COLORS[3], OOT: C.COLORS[4], AMBIG: C.COLORS[5]}


def _min_dr(jets, truth, pt_min=None):
    """Per reco jet: ΔR to the closest truth jet (optionally only truth jets with pt > pt_min); inf if none."""
    if pt_min is not None:
        truth = truth[truth.pt > pt_min]
    _, dr = C.nearest_match(jets.eta, jets.phi, truth.eta, truth.phi)
    return dr


def truth_labels(jets, truth_hs, truth_itpu, truth_ootpu, hs_pt_min=10.0, dr_match=0.3, dr_veto=0.6):
    """Truth category of every reco jet (jagged like ``jets``), from ΔR to the stored truth jets.

    * HS: a TruthHSJet with pT > ``hs_pt_min`` within ``dr_match``
    * QCD (in-time) pile-up: no TruthHSJet (any stored pT, i.e. > 5 GeV) within ``dr_veto``, a TruthITPUJet within ``dr_match``
    * out-of-time (OOT) pile-up: same HS veto, no TruthITPUJet but a TruthOOTPUJet within ``dr_match``
      (in-time wins if both are close)
    * stochastic pile-up: no truth jet of any kind within ``dr_veto``
    * ambiguous: everything else (e.g. a truth jet between ``dr_match`` and ``dr_veto``); usually dropped

    The truth-jet collections are stored only above 5 (HS), 10 (in-time PU) and 15 GeV (OOT PU), so
    "stochastic" really means "no truth jet above these thresholds nearby".
    """
    dr_hs = _min_dr(jets, truth_hs, hs_pt_min)
    dr_hs_any = _min_dr(jets, truth_hs)
    dr_it = _min_dr(jets, truth_itpu)
    dr_oot = _min_dr(jets, truth_ootpu)
    no_hs = dr_hs_any > dr_veto
    label = ak.where(no_hs & (dr_it > dr_veto) & (dr_oot > dr_veto), STOCH, AMBIG)
    label = ak.where(no_hs & (dr_it >= dr_match) & (dr_oot < dr_match), OOT, label)
    label = ak.where(no_hs & (dr_it < dr_match), QCD, label)
    label = ak.where(dr_hs < dr_match, HS, label)
    return label


# =============================================================================
# Tracks, vertices and the simplified fJVT (SuperNtuple)
# =============================================================================
def ghost_values(events, track_values, jet_prefix="AntiKt4EMPFlowJets", fill=np.nan):
    """Values of a per-track array (e.g. ``events.Track_pt``) for the ghost tracks of every jet.

    Returns a jagged array (event, jet, ghost track). This is ``common.gather`` with the index branch
    ``<jet_prefix>_ghostTrack_idx`` (indices into the tracks of the same event); invalid indices give ``fill``.
    """
    return C.gather(track_values, events[f"{jet_prefix}_ghostTrack_idx"], fill=fill)


def clean_tracks(events, max_rel_qoverp_err=0.5):
    """True for tracks with a sensible momentum measurement, sigma(q/p) / |q/p| < ``max_rel_qoverp_err``.

    Use it to drop the rare mis-measured tracks with TeV-PeV pT (same cut as ``common.pv_track_mask(...,
    max_rel_qoverp_err=...)``). Needs Track_qOverP and Track_var_qOverP.
    """
    rel = np.sqrt(np.abs(events.Track_var_qOverP)) / np.abs(events.Track_qOverP)
    return rel < max_rel_qoverp_err


def _flat(x, dtype=None):
    out = ak.to_numpy(ak.flatten(x, axis=None))
    return out.astype(dtype) if dtype is not None else out


def leading_vertex(events, jet_mask=None, track_mask=None, jet_prefix="AntiKt4EMPFlowJets"):
    """Index of the reco vertex that contributes the largest ghost-track pT to each jet (-1 if none).

    Tracks in no vertex (``Track_recoVtx_idx == -1``) and tracks failing ``track_mask`` (jagged bool like the
    tracks, e.g. ``clean_tracks(events)``) are ignored. ``jet_mask`` (jagged bool like the jets) restricts the
    computation to selected jets; the others get -1.
    """
    trk_vtx = events.Track_recoVtx_idx if track_mask is None else ak.where(track_mask, events.Track_recoVtx_idx, -1)
    vtx = ghost_values(events, trk_vtx, jet_prefix, fill=-1)
    pt = ghost_values(events, events.Track_pt, jet_prefix, fill=0.0)
    n_jet = ak.to_numpy(ak.num(vtx, axis=1))
    n_trk = _flat(ak.num(vtx, axis=2))
    jet_id = np.repeat(np.arange(len(n_trk)), n_trk)  # flat jet index of every ghost track
    v, p = _flat(vtx, np.int64), _flat(pt, np.float64)
    ok = v >= 0
    if jet_mask is not None:
        ok &= _flat(jet_mask, bool)[jet_id]
    lead = np.full(len(n_trk), -1, dtype=np.int64)
    if ok.any():
        nv = int(v.max()) + 1
        key, inv = np.unique(jet_id[ok] * nv + v[ok], return_inverse=True)
        sums = np.bincount(inv, weights=p[ok])  # track pT per (jet, vertex) pair
        kj, kv = key // nv, key % nv
        order = np.lexsort((-sums, kj))  # by jet, then by decreasing pT sum
        first = order[np.r_[True, kj[order][1:] != kj[order][:-1]]]
        lead[kj[first]] = kv[first]
    return ak.unflatten(lead, n_jet)


def rpt_pv0(events, jet_prefix="AntiKt4EMPFlowJets", max_rel_qoverp_err=0.5, **pv_track_kwargs):
    """R_pT = (scalar pT sum of the jet's ghost tracks compatible with PV0) / jet pT.

    PV0 compatibility from ``common.pv_track_mask`` (|Δz0 sinθ| < 1 mm, pT > 1 GeV, quality, and the q/p
    cleaning against mis-measured TeV-PeV tracks unless ``max_rel_qoverp_err=None``). Only meaningful inside the
    tracker acceptance (ITk: |eta| < 4.0); jets outside get R_pT ~ 0.
    """
    mask = C.pv_track_mask(events, max_rel_qoverp_err=max_rel_qoverp_err, **pv_track_kwargs)
    pv_pt = ak.where(mask, events.Track_pt, 0.0)
    return ak.sum(ghost_values(events, pv_pt, jet_prefix, fill=0.0), axis=2) / events[f"{jet_prefix}_pt"]


def simple_fjvt(events, n_vtx=None, k_track=2.5, trk_pt_min=0.5, central_eta=2.5, jet_pt_min=20.0,
                max_central_rpt=0.1, max_rel_qoverp_err=0.5, jet_prefix="AntiKt4EMPFlowJets", return_vertex=False):
    """Simplified forward jet vertex tagger for the forward jets (|eta| > ``central_eta``; central jets get NaN).

    For every pile-up vertex i >= 1 with sumPt2 > 0 (RecoVtx is sorted by sum pT^2 and index 0 = PV0 is
    excluded; all vertices, or only the first ``n_vtx`` after PV0) the missing pT of that interaction is

        pTmiss_i = -1/2 * ( k_track * sum_{tracks of i} pT_track + sum_{pile-up-like central jets of i} pT_jet )

    * tracks of i: Track_recoVtx_idx == i, pT > ``trk_pt_min``, |eta| < ``central_eta``; ``k_track`` = 2.5 as in
      the paper (the charged tracks carry only part of the recoil);
    * central jets: pT > ``jet_pt_min``, |eta| < ``central_eta``, pile-up-like, i.e. R_pT w.r.t. PV0 below
      ``max_central_rpt`` (a stand-in for the paper's "fails JVT"; None = no requirement), assigned to the vertex
      that contributes their largest ghost-track pT (``leading_vertex``). Without the pile-up-like requirement,
      the central HS jets that this assignment puts on a pile-up vertex make HS forward jets look pile-up-like.

    fJVT = max_i pTmiss_i . pT_fj / |pT_fj|^2. A forward pile-up jet from vertex i is balanced by the rest of that
    interaction, so pTmiss_i points along it and fJVT is large; HS jets should get small values.
    ``max_rel_qoverp_err`` removes mis-measured tracks (``clean_tracks``) from both terms (None = keep all).

    Returns a jagged array like the jets (and the index of the vertex with the maximum, -1 for central jets, if
    ``return_vertex``). This is a simplified re-implementation, not the ATLAS tool (see notebook 01).
    """
    n_ev = len(events)
    n_reco = int(ak.max(ak.num(events.RecoVtx_sumPt2)))
    nv = n_reco if n_vtx is None else min(n_vtx + 1, n_reco)  # columns 0..nv-1; column 0 (PV0) is never used
    sumpt2 = ak.to_numpy(ak.fill_none(ak.pad_none(events.RecoVtx_sumPt2, nv, clip=True), 0.0))
    valid = sumpt2 > 0  # also drops the dummy vertex (sumPt2 = 0) and the padding
    valid[:, 0] = False
    track_ok = None if max_rel_qoverp_err is None else clean_tracks(events, max_rel_qoverp_err)

    # --- track term: per (event, vertex) vector sum of the vertex tracks
    trk_ev = np.repeat(np.arange(n_ev), ak.to_numpy(ak.num(events.Track_pt)))
    tv = _flat(events.Track_recoVtx_idx, np.int64)
    tpt, teta, tphi = (_flat(events[f"Track_{f}"], np.float64) for f in ("pt", "eta", "phi"))
    sel = (tv >= 1) & (tv < nv) & (tpt > trk_pt_min) & (np.abs(teta) < central_eta)
    if track_ok is not None:
        sel &= _flat(track_ok, bool)
    key = trk_ev[sel] * nv + tv[sel]
    trk_px = np.bincount(key, weights=tpt[sel] * np.cos(tphi[sel]), minlength=n_ev * nv).reshape(n_ev, nv)
    trk_py = np.bincount(key, weights=tpt[sel] * np.sin(tphi[sel]), minlength=n_ev * nv).reshape(n_ev, nv)

    # --- jet term: pile-up-like central jets, assigned to the vertex with the largest ghost-track pT
    jpt_a, jeta_a = events[f"{jet_prefix}_pt"], events[f"{jet_prefix}_eta"]
    n_jet = ak.to_numpy(ak.num(jpt_a))
    jet_ev = np.repeat(np.arange(n_ev), n_jet)
    jpt, jeta, jphi = (_flat(events[f"{jet_prefix}_{f}"], np.float64) for f in ("pt", "eta", "phi"))
    jpx, jpy = jpt * np.cos(jphi), jpt * np.sin(jphi)
    central = (jpt_a > jet_pt_min) & (np.abs(jeta_a) < central_eta)
    if max_central_rpt is not None:
        central = central & (rpt_pv0(events, jet_prefix, max_rel_qoverp_err=max_rel_qoverp_err) < max_central_rpt)
    lead = _flat(leading_vertex(events, central, track_ok, jet_prefix), np.int64)
    selj = _flat(central, bool) & (lead >= 1) & (lead < nv)
    key = jet_ev[selj] * nv + lead[selj]
    jet_px = np.bincount(key, weights=jpx[selj], minlength=n_ev * nv).reshape(n_ev, nv)
    jet_py = np.bincount(key, weights=jpy[selj], minlength=n_ev * nv).reshape(n_ev, nv)

    # --- missing pT per vertex and its projection on every forward jet
    met_x = -0.5 * (k_track * trk_px + jet_px)
    met_y = -0.5 * (k_track * trk_py + jet_py)
    fj = np.flatnonzero(np.abs(jeta) > central_eta)  # forward jets
    ev_f = jet_ev[fj]
    proj = (met_x[ev_f] * jpx[fj, None] + met_y[ev_f] * jpy[fj, None]) / (jpt[fj, None] ** 2)
    proj = np.where(valid[ev_f], proj, -np.inf)
    best = proj.argmax(axis=1)
    val = proj[np.arange(len(fj)), best]
    no_vtx = ~np.isfinite(val)  # no valid pile-up vertex in the event (practically never at mu = 200)
    val[no_vtx], best[no_vtx] = 0.0, -1
    fjvt, vtx = np.full(len(jpt), np.nan), np.full(len(jpt), -1, dtype=np.int64)
    fjvt[fj], vtx[fj] = val, best
    out = ak.unflatten(fjvt, n_jet)
    return (out, ak.unflatten(vtx, n_jet)) if return_vertex else out


# =============================================================================
# Event context from the foundation H5 files (notebook 02)
# =============================================================================
TOKEN_FEATURES = ["log_pt", "eta", "dphi", "Jvt", "JVFCorr", "trkfrac_PV0"]


def leading_vertex_rank(consts):
    """Event-wide sum-pT^2 rank of the vertex with the largest ``jetSumPt`` for every jet (-1: no tracks).

    Uses the ``vertices`` group of ``load_h5`` (fields rank, jetSumPt), which is sorted by jetSumPt.
    Rank 0 is PV0. Purely reconstruction-level.
    """
    v = consts["vertices"]
    has = v["valid"][:, 0] & (v["jetSumPt"][:, 0] > 0)
    return np.where(has, v["rank"][:, 0].astype(np.int64), -1)


def context_rows(jets, rows, k=10, pt_min=20.0, eta_max=2.5):
    """For each jet row in ``rows``: the rows of the other jets of the same event with pt > ``pt_min`` and
    |eta| < ``eta_max`` (hardest first), shape (len(rows), k), padded with -1.

    ``jets`` must be the *unfiltered* table returned by ``load_h5`` (events are contiguous blocks of rows).
    """
    starts, stops = C.event_slices(jets["event_id"].to_numpy())
    evt = np.repeat(np.arange(len(starts)), stops - starts)  # event index of every row
    pt, eta = jets["pt"].to_numpy(), jets["eta"].to_numpy()
    is_ctx = (pt > pt_min) & (np.abs(eta) < eta_max)
    csum = np.cumsum(is_ctx)
    pos = csum - 1 - np.r_[0, csum][starts][evt]  # position among the context jets of the event (pT order)
    table = np.full((len(starts), k), -1, dtype=np.int64)
    keep = is_ctx & (pos < k)
    table[evt[keep], pos[keep]] = np.flatnonzero(keep)
    rows = np.asarray(rows)
    out = table[evt[rows]]
    out[out == rows[:, None]] = -1  # a jet is never its own context
    return out


def _gather(values, ctx):
    """values[ctx] with 0 where ctx == -1."""
    mask = ctx >= 0
    return np.where(mask, np.asarray(values)[np.where(mask, ctx, 0)], 0)


def context_tokens(jets, rows, ctx, max_trkfrac=2.0):
    """Transformer input: one token per context jet with ``TOKEN_FEATURES``
    (log(pt/GeV), eta, Δφ to the forward jet, Jvt, JVFCorr, SumPtTrkPt500_PV0 / pt clipped at ``max_trkfrac``
    against the rare mis-measured tracks with TeV-scale pT). Returns (tokens [n, k, 6] float32, zero padded;
    mask [n, k] bool)."""
    mask = ctx >= 0
    pt = jets["pt"].to_numpy()
    phi_f = jets["phi"].to_numpy()[np.asarray(rows)]
    pt_c = _gather(pt, ctx)
    tokens = np.stack([
        np.log(np.where(mask, pt_c, 1.0)),
        _gather(jets["eta"].to_numpy(), ctx),
        C.delta_phi(_gather(jets["phi"].to_numpy(), ctx), phi_f[:, None]),
        _gather(jets["Jvt"].to_numpy(), ctx),
        _gather(jets["JVFCorr"].to_numpy(), ctx),
        np.clip(_gather(jets["SumPtTrkPt500_PV0"].to_numpy(), ctx) / np.maximum(pt_c, 1e-3), 0.0, max_trkfrac),
    ], axis=-1)
    tokens[~mask] = 0.0
    return tokens.astype(np.float32), mask


def context_features(jets, rows, ctx, lead_rank, jvt_pu_max=0.5):
    """Engineered fJVT-like event-context features of each forward jet (dict name -> array).

    With p_j = pT_j cos(Δφ_j) / pT_fj the projection of central jet j on the forward-jet direction
    (in units of the forward-jet pT):

    * ``ctx_fjvt_pu``  = -Σ p_j over central pile-up-like jets (Jvt < ``jvt_pu_max``), all vertices lumped together
    * ``ctx_fjvt_vtx`` = max(0, max over pile-up vertices v of -Σ p_j over the central jets whose leading vertex is v):
      the jet term of fJVT (vertex from ``leading_vertex_rank``, purely reco; 0 if no central jet comes from a
      pile-up vertex; >= 0 like the ATLAS fJVT)
    * ``ctx_recoil_hs`` = -Σ p_j over central HS-like jets (Jvt >= ``jvt_pu_max``): balance with the hard scatter
    * ``n_ctx_pu`` / ``n_ctx_hs``: number of central pile-up-like / HS-like jets
    """
    rows = np.asarray(rows)
    mask = ctx >= 0
    pt_f = jets["pt"].to_numpy()[rows]
    phi_f = jets["phi"].to_numpy()[rows]
    dphi = C.delta_phi(_gather(jets["phi"].to_numpy(), ctx), phi_f[:, None])
    proj = np.where(mask, _gather(jets["pt"].to_numpy(), ctx) * np.cos(dphi), 0.0) / pt_f[:, None]
    jvt = _gather(jets["Jvt"].to_numpy(), ctx)
    pu_like = mask & (jvt < jvt_pu_max)
    hs_like = mask & ~pu_like
    vtx = np.where(mask, _gather(lead_rank, ctx), -1)
    same_vtx = ((vtx[:, :, None] == vtx[:, None, :]) & mask[:, None, :]).astype(np.float64)
    per_vtx = -np.einsum("nkl,nl->nk", same_vtx, proj)  # recoil of the vertex of context jet k
    from_pu_vtx = mask & (vtx > 0)
    return {
        "ctx_fjvt_pu": -np.sum(np.where(pu_like, proj, 0.0), axis=1),
        "ctx_fjvt_vtx": np.max(np.where(from_pu_vtx, per_vtx, 0.0), axis=1, initial=0.0),
        "ctx_recoil_hs": -np.sum(np.where(hs_like, proj, 0.0), axis=1),
        "n_ctx_pu": pu_like.sum(axis=1),
        "n_ctx_hs": hs_like.sum(axis=1),
    }


# =============================================================================
# Evaluation
# =============================================================================
def rejection_in_bins(x, y_true, score, bins, sig_eff=0.85, min_count=20, n_boot=50, seed=1):
    """Background rejection at signal efficiency ``sig_eff``, with the threshold set separately in each bin of x.

    Returns (bin centres, rejection, uncertainty). The uncertainty is the standard deviation over ``n_boot``
    bootstrap resamplings of the jets of the bin, so it includes the fluctuation of the threshold (finite signal
    sample) as well as of the background efficiency (statistical only; jets of one event are treated as independent).
    Bins with fewer than ``min_count`` signal or background jets are NaN.
    """
    x, y, s = np.asarray(x), np.asarray(y_true), np.asarray(score)
    rng = np.random.default_rng(seed)
    nb = len(bins) - 1
    rej, err = np.full(nb, np.nan), np.full(nb, np.nan)
    for b in range(nb):
        m = (x >= bins[b]) & (x < bins[b + 1]) & np.isfinite(s)
        yb, sb = y[m], s[m]
        if np.sum(yb == 1) < min_count or np.sum(yb == 0) < min_count:
            continue
        rej[b] = C.rejection_at(sig_eff, yb, sb)
        reps = []
        for _ in range(n_boot):
            i = rng.integers(0, len(yb), len(yb))
            if 0 < yb[i].sum() < len(i):
                reps.append(C.rejection_at(sig_eff, yb[i], sb[i]))
        reps = np.asarray(reps)
        reps = reps[np.isfinite(reps)]
        if len(reps) > 1:
            err[b] = reps.std(ddof=1)
    return 0.5 * (np.asarray(bins[1:]) + np.asarray(bins[:-1])), rej, err


def decorate(ax, sample, text=None):
    """ATLAS label inside the top-left corner on two lines ('ATLAS' / 'Simulation Internal', mplhep ``loc=2``,
    which leaves room for a legend in the top-right corner), the sample label above the frame, and an optional
    annotation (e.g. the eta / pT range) just below the ATLAS label."""
    C.atlas_label(ax, sample=sample, loc=2)
    if text:  # fixed offset in points below the top edge, so it does not depend on the axes height
        ax.annotate(text, xy=(0.04, 1.0), xycoords="axes fraction", xytext=(0, -56), textcoords="offset points",
                    va="top")
    return ax


def add_headroom(ax, ymin, ymax, logy, data_fraction=0.6):
    """Set the y range such that the data use only the lower ``data_fraction`` of the axes (labels go on top)."""
    if logy:
        lo = max(ymin, 1e-6)
        ax.set_ylim(lo, lo * (ymax / lo) ** (1.0 / data_fraction))
    else:
        ax.set_ylim(0.0, ymax / data_fraction)


def plot_hists(ax, series, bins, xlabel, ylabel="Fraction of jets", logy=False, clip=True, legend_loc="upper right"):
    """Step histograms normalised to unit sum. ``series`` = {label: (values, colour)}.

    With ``clip`` the under- and overflow are put into the first and last bin."""
    bins = np.asarray(bins, dtype=float)
    lo, hi = np.inf, 0.0
    for label, (values, color) in series.items():
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        if clip:
            v = np.clip(v, bins[0], bins[-1] - 1e-6 * (bins[-1] - bins[0]))
        h, _ = np.histogram(v, bins=bins)
        h = h / len(v)
        ax.stairs(h, bins, color=color, lw=2, label=label)
        if np.any(h > 0):
            lo, hi = min(lo, h[h > 0].min()), max(hi, h.max())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(bins[0], bins[-1])
    if logy:
        ax.set_yscale("log")
    if hi > 0:
        add_headroom(ax, 0.5 * lo, hi, logy)
    ax.legend(loc=legend_loc, fontsize="small")
    return ax


def plot_rocs_styled(ax, curves, colors, linestyles=None, xmin=0.5, sig_label="HS jet efficiency",
                     bkg_label="Pile-up jet rejection", random_line=True, legend_loc="upper right"):
    """``common.plot_rocs`` for {label: (y_true, score)} with one colour (and line style) per curve, in the order of
    ``curves`` (high score = HS). Adds the line of a random tagger (rejection = 1 / efficiency) and head room."""
    linestyles = list(linestyles) if linestyles is not None else ["-"] * len(curves)
    if not len(colors) == len(linestyles) == len(curves):
        raise ValueError("need one colour and one line style per curve")
    C.plot_rocs(ax, curves, sig_label=sig_label, bkg_label=bkg_label, xmin=xmin,
                colors=dict(zip(curves, colors)), linestyles=dict(zip(curves, linestyles)))
    if random_line:
        x = np.linspace(xmin, 1.0, 100)
        ax.plot(x, 1.0 / x, color="grey", ls=":", lw=1.5, label="Random")
    ymax = max([np.nanmax(line.get_ydata()) for line in ax.get_lines() if len(line.get_ydata())] + [5.0])
    add_headroom(ax, 0.9, ymax, logy=True, data_fraction=0.55)
    ax.legend(loc=legend_loc, fontsize="small")
    return ax
