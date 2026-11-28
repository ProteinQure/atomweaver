#!/usr/bin/env python3
"""Apply a HYBRID (Learned + NDM-geometric) read-out to exported cloud PDBs.

This is the hybrid sibling of ``apply_learned_readout.py``. It produces a Learned-logits-shaped
per-position distribution over the candidate vocabulary (= the Learned head's ``classes``), but
blends in the NDM geometric matcher so that NDM drives NON-canonical identity while the Learned
head owns canonical identity. The combination is HAND-CRAFTED (fixed, interpretable formulas from
``atomweaver.joint_diffusion.hybrid_readout``): a parameterized NDM "cliff" transform turns the raw geometric score vector into
a distribution, and a per-candidate-class blend merges it with the Learned distribution. Nothing is
fitted -- every knob (eps, m, beta, gamma) is a named constant in the chosen preset.

Two inputs:
  * Learned head (--head) : the SAME frozen logreg bundle apply_learned_readout.py consumes
                             (bundle = {clf, classes}). Defines the candidate vocabulary.
                             ``--vocab {canon20,full300,exp450}`` selects a shipped head by name
                             (default full300); --head overrides it with an arbitrary bundle.
  * NDM ref-DB (--ref-db) : the reference residue library .pt (reference_library.pt),
                             scored with GeometricMatcher at penalties atom0.5/elem0.3/chir50.
                             Must cover the head's classes. Any class missing from it can never
                             be called.

Output ``preds.json`` mirrors apply_learned_readout.py's schema (meta / classes / designs), where
each design carries per-site ``argmax`` (top-1) AND ``probs`` (the [L, C] normalized distribution,
aligned to ``classes``) -- the logits-shaped output for the DMS correlation pipeline. Optionally
also dumps the distributions to a .pt/.npz via --dump-distributions.

CPU only. Element vocab pinned to 5 (production). Ships to the DMS pipeline.

Example
-------
    python apply_hybrid_readout.py \
        --head   data/readout_head_full300.joblib \
        --ref-db data/reference_library.pt \
        --clouds out/clouds \
        --preset b2_balanced \
        --out    out/preds.json
"""

import glob
import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
import typer

from atomweaver.joint_diffusion import hybrid_readout as H
from atomweaver.joint_diffusion.readout_features import geometry_features
from atomweaver.joint_diffusion.reference_library import ReferenceLibrary

app = typer.Typer(add_completion=False, help=__doc__)

MAXSC = 16
# ---------------------------------------------------------------------------- vocabulary registry
# Named candidate vocabularies. --vocab picks one; each entry names the ship head that defines the
# candidate classes and the NDM reference library those classes were fit against. ``ref_db: None``
# means the vocabulary needs no library at all: canon20 is pure-canonical, so NDM is skipped.
#
# NOTE exp450 is NOT a superset of full300: the two overlap heavily but each has classes the other
# lacks. So a head and its reference library are a PAIR -- pointing exp450 at a library that predates
# it leaves its new classes with -inf NDM scores (silently uncallable). The coverage check below
# reports exactly that, and `ref_db` here is the hook for pinning a matched library per vocabulary.
VOCABS = {
    "canon20": {"head": "data/readout_head_canon20.joblib", "ref_db": None},
    "full300": {"head": "data/readout_head_full300.joblib", "ref_db": "data/reference_library.pt"},
    "exp450": {"head": "data/readout_head_exp450.joblib", "ref_db": "data/expanded450_library.pt"},
}
DEF_VOCAB = "full300"
ELMAP = {"C": 1, "N": 2, "O": 3, "S": 4}  # sidechain char -> DB element index (+1); default 4=X
BB_EL = [1, 0, 0, 2]
# Read-time count gate thresholds (always on): near-empty = <= COUNT_NEAREMPTY generated sidechain
# heavy atoms; big = >= COUNT_BIG sidechain heavy atoms. See apply_count_gate.
COUNT_NEAREMPTY = 1
COUNT_BIG = 3


def apply_count_gate(P, class_sc, gen):
    """Read-time count gate on a final ``[L, C]`` hybrid (NDM/geometric) read-out distribution.

    A position whose atom cloud generated ``<= COUNT_NEAREMPTY`` sidechain heavy atoms cannot be read
    out as a residue with ``>= COUNT_BIG`` sidechain heavy atoms: those classes are zeroed and each row
    is renormalized. This forbids ONLY "near-empty -> big" fabrication (overcount and moderate
    undercount are left untouched), the failure where a correctly near-empty atom cloud has too few
    atom-atom distances to discriminate and so spuriously matches large residues. ``class_sc`` is the
    per-class sidechain heavy-atom count (``num_atoms - 4``, so classes absent from the ref-DB that are
    passed as -1 are never "big"); ``gen`` is the per-position generated sidechain-atom count.

    If zeroing the big classes would empty a row (its mass sat entirely on big residues, so no
    distributional signal survives among the small classes), that row falls back to the allowed small
    class(es) whose heavy-atom count best matches what the cloud actually generated (``|class_sc - gen|``
    minimal) -- the same count-consistency the gate enforces (0 atoms -> a 0-atom residue, 1 -> a
    1-atom residue), not an arbitrary pick. The output is always a valid per-row distribution. Returns
    a new array; ``P`` is not modified in place.
    """
    P = np.array(P, dtype=float, copy=True)
    gen = np.asarray(gen, dtype=float).reshape(-1)
    class_sc = np.asarray(class_sc, dtype=float)
    near_empty = gen <= COUNT_NEAREMPTY
    big = class_sc >= COUNT_BIG
    P[np.ix_(near_empty, big)] = 0.0
    row = P.sum(1, keepdims=True)
    emptied = row.reshape(-1) == 0  # a gated row whose mass sat entirely on big residues
    small = (class_sc >= 0) & ~big  # real small residues (exclude big and DB-absent -1 sentinels)
    if emptied.any() and small.any():
        # No signal survives among the small classes here, so prefer the one(s) whose atom count is
        # closest to the few atoms generated at that position.
        dist = np.where(small, np.abs(class_sc[None, :] - gen[:, None]), np.inf)  # [L, C]
        for p in np.nonzero(emptied)[0]:
            P[p] = (dist[p] == dist[p].min()).astype(float)  # mass on the closest-count small class(es)
        row = P.sum(1, keepdims=True)
    row[row == 0] = 1.0  # last-resort guard (no real small class at all); unreachable for real vocabs
    return P / row


CANON = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}


# ---------------------------------------------------------------------------- cloud parse + tensors
def _cloud_chain_ids(lines):
    for ln in lines:
        if ln.startswith("REMARK  ATOMWEAVER_CHAINS "):
            _, _, input_chain, generated_chain = ln.split()
            return input_chain, generated_chain
    return "B", "C"


def label_cloud(path, labels):
    """Write final read-out labels into generated ATOM records; preserve every other byte."""
    path = Path(path)
    lines = path.read_bytes().decode().splitlines(keepends=True)
    _, generated_chain = _cloud_chain_ids(lines)
    residues = list(
        dict.fromkeys(line[22:27] for line in lines if line.startswith("ATOM") and line[21] == generated_chain)
    )
    if len(residues) != len(labels):
        raise ValueError(f"{path}: {len(residues)} generated residues but {len(labels)} read-out labels")
    if any(not 1 <= len(code) <= 3 or not code.isascii() or not code.isalnum() for code in labels):
        raise ValueError("Read-out labels must be 1-3 ASCII letters/digits to fit PDB residue names")
    names = dict(zip(residues, labels, strict=True))
    updated = [
        line[:17] + f"{names[line[22:27]]:>3s}" + line[20:]
        if line.startswith("ATOM") and line[21] == generated_chain
        else line
        for line in lines
    ]
    path.write_bytes("".join(updated).encode())


def parse_cloud(path):
    lines = Path(path).read_text().splitlines()
    input_chain, generated_chain = _cloud_chain_ids(lines)
    chains = {input_chain: {}, generated_chain: {}}
    order = {input_chain: [], generated_chain: []}
    for ln in lines:
        if not ln.startswith("ATOM"):
            continue
        ch = ln[21]
        if ch not in chains:
            continue
        an = ln[12:16].strip()
        rn = ln[17:20].strip()
        rnum = ln[22:27]
        xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        d = chains[ch]
        if rnum not in d:
            d[rnum] = {"rn": rn, "bb": {}, "sc": []}
            order[ch].append(rnum)
        r = d[rnum]
        if an in ("N", "CA", "C", "O"):
            r["bb"][an] = xyz
        else:
            try:
                slot = int(an[1:]) - 1
            except ValueError:
                slot = len(r["sc"])
            r["sc"].append((slot, an[0], xyz))
    return [chains[generated_chain][r] for r in order[generated_chain]], [
        chains[input_chain][r] for r in order[input_chain]
    ]


def build_tensors(Cres):
    L = len(Cres)
    bb = torch.zeros(L, 4, 3)
    bm = torch.zeros(L, 4, dtype=torch.bool)
    sc = torch.zeros(L, MAXSC, 3)
    sm = torch.zeros(L, MAXSC, dtype=torch.bool)
    sel = torch.zeros(L, MAXSC, dtype=torch.long)
    for i, rr in enumerate(Cres):
        for bi, bn in enumerate(["N", "CA", "C", "O"]):
            if bn in rr["bb"]:
                bb[i, bi] = torch.tensor(rr["bb"][bn])
                bm[i, bi] = True
        for slot, elc, xyz in rr["sc"]:
            if 0 <= slot < MAXSC:
                sc[i, slot] = torch.tensor(xyz)
                sm[i, slot] = True
                sel[i, slot] = ELMAP.get(elc, 4)
    return bb, bm, sc, sm, sel


def learned_features(Cres, bb, bm, sc, sm, sel):
    """294-dim feature identical to apply_learned_readout.build_features / score_shipcfg.cpp_features."""
    L = len(Cres)
    xyz = torch.cat([bb, sc], 1)
    m = torch.cat([bm, sm], 1)
    fe = torch.full((L, 4 + MAXSC), 4, dtype=torch.long)
    for j in range(4):
        fe[:, j] = torch.where(bm[:, j], torch.tensor(BB_EL[j]), torch.tensor(4))
    for j in range(MAXSC):
        e = sel[:, j]
        fmap = torch.tensor([4, 0, 1, 2, 3])[e.clamp(0, 4)]
        fe[:, 4 + j] = torch.where(sm[:, j], fmap, torch.tensor(4))
    xyz = xyz[:, :20]
    m = m[:, :20]
    fe = fe[:, :20]
    feat = geometry_features(xyz, m, fe)

    def dih(p0, p1, p2, p3):
        b0 = p0 - p1
        b1 = p2 - p1
        b2 = p3 - p2
        b1 = b1 / (np.linalg.norm(b1) + 1e-9)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))

    pp = np.zeros((L, 4), np.float32)

    def g(i, a):
        b = Cres[i]["bb"]
        return np.array(b[a]) if a in b else None

    for i in range(L):
        N, CA, C = g(i, "N"), g(i, "CA"), g(i, "C")
        if i > 0 and all(x is not None for x in (g(i - 1, "C"), N, CA, C)):
            a = dih(g(i - 1, "C"), N, CA, C)
            pp[i, 0] = np.sin(np.radians(a))
            pp[i, 1] = np.cos(np.radians(a))
        if i < L - 1 and all(x is not None for x in (N, CA, C, g(i + 1, "N"))):
            bt = dih(N, CA, C, g(i + 1, "N"))
            pp[i, 2] = np.sin(np.radians(bt))
            pp[i, 3] = np.cos(np.radians(bt))
    return np.concatenate([np.nan_to_num(feat, nan=-1.0), pp], 1).astype(np.float32)


@app.command()
def main(
    head: Optional[str] = typer.Option(
        None,
        "--head",
        help="Learned head bundle (.joblib); defines the candidate vocab. "
        "Overrides --vocab; defaults to the --vocab ship head.",
    ),
    vocab: str = typer.Option(
        DEF_VOCAB,
        "--vocab",
        help=f"Named candidate vocabulary -- picks the ship head. One of {list(VOCABS)} (default {DEF_VOCAB}).",
    ),
    ref_db: Optional[str] = typer.Option(
        None,
        "--ref-db",
        help="NDM reference residue library (.pt). "
        "Required only when NDM is actually used; skipped for --vocab canon20 / any pure-canonical vocab.",
    ),
    clouds: str = typer.Option(
        ...,
        "--clouds",
        help="Exported cloud PDBs; generated-chain residue names are updated in place from the read-out.",
    ),
    out: str = typer.Option(..., "--out", help="Output preds.json."),
    preset: str = typer.Option(
        "b2_balanced",
        "--preset",
        help=f"Named hybrid preset (default b2_balanced, DMS-validated): {list(H.SHIP_PRESETS)}",
    ),
    atom_penalty: float = typer.Option(0.5, "--atom-penalty"),
    elem_penalty: float = typer.Option(0.3, "--elem-penalty"),
    chir_penalty: float = typer.Option(50.0, "--chir-penalty"),
    dump_distributions: Optional[str] = typer.Option(
        None, "--dump-distributions", help="Also dump [L,C] probs to .pt/.npz."
    ),
):
    """Read residue identity off cloud PDBs with a hand-crafted Learned+NDM hybrid."""
    torch.set_num_threads(int(os.environ.get("NTHREADS", "8")))
    if preset not in H.SHIP_PRESETS:
        raise typer.BadParameter(f"--preset must be one of {list(H.SHIP_PRESETS)}")
    pr = H.SHIP_PRESETS[preset]

    # --- resolve the candidate vocabulary ---
    if vocab not in VOCABS:
        raise typer.BadParameter(f"--vocab must be one of {list(VOCABS)}")

    # --- resolve the head: an explicit --head always wins over the --vocab ship head ---
    # ``vocab_label`` is what lands in preds.json meta. A head that is not a ship head is reported as
    # "custom" rather than inheriting the --vocab name.
    if head is None:
        head = VOCABS[vocab]["head"]
        vocab_label = vocab
        # The vocabulary also supplies the library its head was fit against, when it pins one.
        if ref_db is None:
            ref_db = VOCABS[vocab]["ref_db"]
        if not Path(head).is_file():
            raise typer.BadParameter(
                f"--vocab {vocab} expects the ship head at {head}, which is not present. "
                "Pass --head explicitly, or install that head under data/."
            )
    else:
        ship = VOCABS[vocab]["head"]
        same = Path(head).resolve() == Path(ship).resolve()
        vocab_label = vocab if same else "custom"
        if not same and vocab != DEF_VOCAB:
            typer.echo(
                f"[apply_hybrid_readout] NOTE: explicit --head given; --vocab {vocab} head-swap ignored ({head})."
            )

    # --- Learned head defines the candidate vocabulary ---
    bundle = joblib.load(head)
    clf = bundle["clf"]
    classes = [str(c) for c in bundle["classes"]]
    cls_idx = {c: i for i, c in enumerate(classes)}
    is_canon = np.array([c in CANON for c in classes])

    # --- decide whether the NDM geometric matcher is actually consumed ([2]) ---
    # The blend only reads qN (the NDM cliff) when the family is not pure-Learned AND there is at
    # least one non-canonical candidate. A canon-only vocabulary (--vocab canon20, or any all-canon head)
    # collapses every blend to pure Learned (w_canon=1 => P=pL), so NDM/ref-DB are never needed.
    need_ndm = (pr["family"] != "pure_learned") and (not bool(is_canon.all()))
    if need_ndm and ref_db is None:
        raise typer.BadParameter(
            "--ref-db is required for this preset/head (NDM is used). "
            "Pass --vocab canon20 (or a pure-canonical head / pure_learned preset) to skip it."
        )

    NDM = ndm_col = num_types = representable = None
    class_sc = None  # per-Learned-class sidechain heavy-atom count, for the read-time count gate
    if need_ndm:
        library = ReferenceLibrary.load(ref_db)
        NDM = library.matcher(
            element_mismatch_penalty=elem_penalty,
            atom_mismatch_penalty=atom_penalty,
            chirality_mismatch_penalty=chir_penalty,
            repack_prediction=os.environ.get("ATOMWEAVER_DISC_REPACK", "1").strip() not in {"0", "false", "False", ""},
        )
        representable = library.representable
        ccd_to_idx = library.ccd_to_idx
        num_types = len(library.data["metadata"])
        # candidate col in the DB type space per Learned class (-1 => not in DB; NDM score = -inf there)
        ndm_col = np.array([ccd_to_idx.get(c, -1) for c in classes], dtype=np.int64)
        # per-Learned-class sidechain heavy-atom count for the read-time count gate: num_atoms counts all
        # heavy atoms including the 4 backbone (N, CA, C, O), so -4 is sidechain-only, matching gen.
        meta = library.data["metadata"]
        class_sc = np.array([(meta[j]["num_atoms"] - 4) if j >= 0 else -1 for j in ndm_col], dtype=float)
        # A class absent from the ref-DB scores -inf under NDM, so the blend can never call it.
        missing = [c for c, j in zip(classes, ndm_col, strict=True) if j < 0]
        if missing:
            shown = ", ".join(missing[:12]) + (f", ... (+{len(missing) - 12} more)" if len(missing) > 12 else "")
            typer.secho(
                f"[apply_hybrid_readout] WARNING: {len(missing)}/{len(classes)} candidate classes are absent "
                f"from --ref-db {ref_db} and can NEVER be called (NDM score -inf): {shown}",
                fg=typer.colors.YELLOW,
                err=True,
            )
    else:
        typer.echo("[apply_hybrid_readout] canon-only vocab -> NDM/ref-DB skipped (blend collapses to pure Learned).")

    files = sorted(glob.glob(os.path.join(clouds, "*.pdb")))
    if not files:
        raise typer.BadParameter(f"no *.pdb under {clouds}")
    typer.echo(
        f"[apply_hybrid_readout] preset={preset} classes={len(classes)} files={len(files)} "
        f"penalties=atom{atom_penalty}/elem{elem_penalty}/chir{chir_penalty}"
    )

    designs = []
    dist_store = {}
    for path in files:
        name = Path(path).stem
        Cres, Bres = parse_cloud(path)
        if not Cres:
            continue
        L = len(Cres)
        bb, bm, sc, sm, sel = build_tensors(Cres)
        if need_ndm:
            # NDM logits -> [L, num_types], masked to representable
            outp = NDM(
                predicted_coords=sc.unsqueeze(0),
                predicted_mask=sm.unsqueeze(0),
                backbone_coords=bb.unsqueeze(0),
                backbone_mask=bm.unsqueeze(0),
                predicted_element_types=(sel.unsqueeze(0) - 1),
            )
            lg = outp
            lg = lg.masked_fill(~representable.view(1, 1, -1), float("-inf"))[0].numpy()  # [L, num_types]
            # gather NDM score onto the Learned class order (-inf for classes absent from DB)
            sN = np.full((L, len(classes)), -np.inf, dtype=np.float64)
            has = ndm_col >= 0
            sN[:, has] = lg[:, ndm_col[has]]
        else:
            # canon-only vocab: NDM is unused (w_canon=1 zeroes the qN term), so a dummy score matrix
            # keeps the exact apply_preset code path (output byte-identical) with no NDM forward pass.
            sN = np.zeros((L, len(classes)), dtype=np.float64)

        F = learned_features(Cres, bb, bm, sc, sm, sel)
        pL = np.asarray(clf.predict_proba(F), dtype=np.float64)  # [L, len(classes)]

        P = H.apply_preset(pL, sN, is_canon, pr)  # [L, C] normalized distribution
        if class_sc is not None:
            # Read-time count gate: a near-empty cloud cannot be read out as a big residue.
            P = apply_count_gate(P, class_sc, sm.sum(-1))
            n_gated = int((np.asarray(sm.sum(-1)).reshape(-1) <= COUNT_NEAREMPTY).sum())
            if n_gated:
                typer.echo(f"[apply_hybrid_readout] {name}: count gate applied at {n_gated} near-empty site(s)")
        rs = P.sum(1)
        assert np.allclose(rs, 1.0, atol=1e-5), f"{name} rows not normalized: {rs.min()},{rs.max()}"

        # strictly-positive export: floor every prob at 1e-12 and renormalize so NO class is ever
        # exactly 0 in the output and rows still sum to 1. round(6) is dropped so tiny-but-nonzero
        # blend probs survive (float32 preserves ~1e-12). This lets any consumer log() safely with no
        # floor of their own (fixes dropped-canonicals -inf in the DMS log-averaging AND the prior
        # round(6) tie artifact). The floor is far below the max, so argmax is unchanged.
        P = np.maximum(P, 1e-12)
        P = P / P.sum(axis=1, keepdims=True)

        argmax = [classes[i] for i in P.argmax(1)]
        rec = {
            "name": name,
            "length": L,
            "sites": list(range(1, L + 1)),
            "argmax": argmax,
            "probs": P.astype(np.float32).tolist(),
        }
        gt = [Bres[i]["rn"] for i in range(min(len(Bres), L))]
        if gt:
            rec["gt"] = gt
        designs.append(rec)
        if dump_distributions:
            dist_store[name] = P.astype(np.float32)

    payload = {
        "meta": {
            "head": os.path.abspath(head),
            "ref_db": (os.path.abspath(ref_db) if ref_db else None),
            "clouds": os.path.abspath(clouds),
            "preset": preset,
            "preset_params": pr,
            "penalties": {"atom": atom_penalty, "elem": elem_penalty, "chir": chir_penalty},
            "n_designs": len(designs),
            "n_classes": len(classes),
            "vocab": vocab_label,
            "canon20": bool(is_canon.all()),  # retained for back-compat
            "element_vocab": "5",
            "mode": "hybrid",
        },
        "classes": classes,
        "designs": designs,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(payload, open(out, "w"), indent=1, default=float)
    for design in designs:
        label_cloud(Path(clouds) / f"{design['name']}.pdb", design["argmax"])
    typer.echo(f"[apply_hybrid_readout] wrote {out} ({len(designs)} designs)")
    if dump_distributions:
        ext = Path(dump_distributions).suffix.lower()
        if ext == ".pt":
            torch.save({"classes": classes, "distributions": dist_store}, dump_distributions)
        elif ext == ".npz":
            np.savez(
                dump_distributions,
                classes=np.array(classes),
                names=np.array(list(dist_store.keys())),
                **{f"P__{k}": v for k, v in dist_store.items()},
            )
        else:
            raise typer.BadParameter("--dump-distributions must end in .pt or .npz")
        typer.echo(f"[apply_hybrid_readout] dumped distributions -> {dump_distributions}")


if __name__ == "__main__":
    app()
