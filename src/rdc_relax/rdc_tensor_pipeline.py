"""RDC alignment-tensor-conditioned structure baseline.

Phase map+download:
  - query BMRB->PDB mappings for RDC entries
  - download experimental PDB files from RCSB
Phase fit:
  - parse experimental PDB, match entity sequence, build N-H bond unit vectors
    (place amide H geometrically if absent)
  - fit traceless alignment tensor (5 parameters) by least squares to 1DNH RDCs
  - evaluate in-sample and 5-fold cross-validated RDC predictions
"""
import argparse
import json
import os
import re
import time
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.bmrb.io/v2"
HEADERS = {"Application": "J-RDC-relaxation-extension/1.0"}
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
       "MSE": "M", "SEC": "U", "PYL": "O"}


def get_json(session, url, timeout=60, retries=3):
    last = None
    for a in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = repr(e)
        time.sleep(1 + a)
    print("  [warn]", url, last)
    return None


def phase_map(base, threads=8):
    outdir = os.path.join(base, "data", "rdc_tensor")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "bmrb_pdb_map.json")
    if os.path.exists(out):
        d = json.load(open(out))
        print(f"[map] cached entries={len(d)}")
        return d
    lists = [json.loads(l) for l in open(os.path.join(base, "data", "processed", "rdc_lists.jsonl"), encoding="utf-8")]
    entries = sorted({str(r["entry_id"]) for r in lists})
    session = requests.Session()
    session.headers.update(HEADERS)

    def fetch(eid):
        d = get_json(session, f"{API}/search/get_pdb_ids_from_bmrb_id/{eid}", timeout=30)
        return eid, d

    res = {}
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(fetch, eid) for eid in entries]
        for i, f in enumerate(as_completed(futs)):
            eid, d = f.result()
            res[eid] = d or []
            if (i + 1) % 30 == 0:
                print(f"[map] {i+1}/{len(entries)}", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print(f"[map] entries={len(res)} with_mapping={sum(1 for v in res.values() if v)}")
    return res


def phase_download(base, threads=8):
    mp = json.load(open(os.path.join(base, "data", "rdc_tensor", "bmrb_pdb_map.json")))
    pdbs = set()
    for v in mp.values():
        for x in v:
            if x.get("match_type") in ("Exact", "Author Provided", "Blast Match", "BLAST Match") or True:
                pid = x.get("pdb_id")
                if pid:
                    pdbs.add(str(pid).upper())
    outdir = os.path.join(base, "data", "rdc_tensor", "pdb_exp")
    os.makedirs(outdir, exist_ok=True)
    todo = [p for p in sorted(pdbs) if not (os.path.exists(os.path.join(outdir, f"{p}.pdb")) and os.path.getsize(os.path.join(outdir, f"{p}.pdb")) > 500)]
    print(f"[dl] unique PDBs={len(pdbs)} todo={len(todo)}")

    def fetch(p):
        path = os.path.join(outdir, f"{p}.pdb")
        try:
            r = requests.get(f"https://files.rcsb.org/download/{p}.pdb", timeout=60)
            if r.status_code == 200 and "ATOM" in r.text:
                tmp = path + ".tmp"
                open(tmp, "w").write(r.text)
                os.replace(tmp, path)
                return p, True
            return p, False
        except Exception:
            return p, False

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for i, f in enumerate(as_completed([ex.submit(fetch, p) for p in todo])):
            p, good = f.result()
            ok += good
            fail += (not good)
            if (i + 1) % 25 == 0:
                print(f"[dl] {i+1}/{len(todo)} ok={ok} fail={fail}", flush=True)
    print(f"[dl] done ok={ok} fail={fail}")


# ---------------- structure parsing ----------------
def parse_pdb_chains(pdb_path):
    """Return dict chain -> {'seq': str, 'res': list of dict with names and coords of N, CA, C, H}"""
    chains = {}
    cur_model = None
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("MODEL"):
                if cur_model is None:
                    cur_model = 1
                else:
                    break  # only first model
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in ("N", "CA", "C", "H", "HN"):
                continue
            altloc = line[16]
            if altloc not in (" ", "A", ""):
                continue
            chain = line[21]
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            icode = line[26]
            resname = line[17:20].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            ch = chains.setdefault(chain, {})
            key = (resnum, icode)
            r = ch.setdefault(key, {"resname": resname, "N": None, "CA": None, "C": None, "H": None})
            if atom in ("H", "HN") and r["H"] is None:
                r["H"] = np.array([x, y, z])
            elif atom in ("N", "CA", "C") and r[atom] is None:
                r[atom] = np.array([x, y, z])
    out = {}
    for ch, d in chains.items():
        keys = sorted(d.keys())
        seq_chars = []
        residues = []
        for k in keys:
            r = d[k]
            if r["N"] is None or r["CA"] is None or r["C"] is None:
                continue
            seq_chars.append(AA3.get(r["resname"], "X"))
            residues.append((k, r))
        out[ch] = {"seq": "".join(seq_chars), "residues": residues, "keys": [str(k) for k in keys]}
    return out


def match_chain(chains, target_seq):
    """Find chain and offset giving best match to target_seq. Returns (chain, offset, residues) or None."""
    best = None
    L = len(target_seq)
    import difflib
    for ch, d in chains.items():
        s = d["seq"]
        if not s:
            continue
        idx = s.find(target_seq)
        if idx >= 0:
            return ch, idx, d["residues"][idx:idx + L]
        # fallback: SequenceMatcher longest block
        m = difflib.SequenceMatcher(None, target_seq, s).find_longest_match(0, L, 0, len(s))
        if m.size >= 0.85 * L:
            # extend start to cover full length if possible
            off = m.b - m.a
            if off >= 0 and off + L <= len(s):
                sub = s[off:off + L]
                ident = sum(1 for a, b in zip(target_seq, sub) if a == b) / max(L, 1)
                if ident >= 0.9:
                    cand = (ident, ch, off, d["residues"][off:off + L])
                    if best is None or cand[0] > best[0]:
                        best = cand
    if best is not None:
        return best[1], best[2], best[3]
    return None


def bond_vectors(residues, positions):
    """Compute N-H unit vectors for given 0-based positions in matched residue list.
    Returns dict pos -> unit vector (3,) for positions with computable geometry."""
    out = {}
    n = len(residues)
    for pos in positions:
        if pos < 0 or pos >= n:
            continue
        _, r = residues[pos]
        N, CA, C = r["N"], r["CA"], r["C"]
        if r["H"] is not None:
            H = r["H"]
        else:
            if pos == 0:
                continue
            _, rprev = residues[pos - 1]
            Cprev = rprev["C"]
            if Cprev is None:
                continue
            u1 = CA - N
            u2 = Cprev - N
            n1 = np.linalg.norm(u1); n2 = np.linalg.norm(u2)
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            hdir = -(u1 / n1 + u2 / n2)
            nh = np.linalg.norm(hdir)
            if nh < 1e-6:
                continue
            H = N + 1.01 * hdir / nh
        v = H - N
        nv = np.linalg.norm(v)
        if nv < 1e-6:
            continue
        out[pos] = v / nv
    return out


def design_matrix(us):
    # u: [n,3]; traceless symmetric tensor basis
    ux, uy, uz = us[:, 0], us[:, 1], us[:, 2]
    X = np.column_stack([ux * ux - uz * uz, uy * uy - uz * uz, 2 * ux * uy, 2 * ux * uz, 2 * uy * uz])
    return X


def fit_predict(Xtr, ytr, Xte):
    coef, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    return Xte @ coef, coef


def r2m(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return None
    return {"n": int(len(p)), "r": float(np.corrcoef(p, e)[0, 1]),
            "MAE": float(np.mean(np.abs(p - e))), "RMSE": float(np.sqrt(np.mean((p - e) ** 2))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}


def phase_fit(base, kfold=5):
    lists = [json.loads(l) for l in open(os.path.join(base, "data", "processed", "rdc_lists.jsonl"), encoding="utf-8")]
    lists = [r for r in lists if r.get("rdc_pair") == "H-N" and r["n_values"] >= 5]
    mp = json.load(open(os.path.join(base, "data", "rdc_tensor", "bmrb_pdb_map.json")))
    pdbdir = os.path.join(base, "data", "rdc_tensor", "pdb_exp")
    cache_chains = {}
    pooled_ins = {"p": [], "e": []}
    pooled_cv = {"p": [], "e": []}
    per_list = []
    matched = 0; unmatched_struct = 0; unmatched_geom = 0
    for r in lists:
        eid = str(r["entry_id"])
        seq = r["seq"]
        # candidate PDB IDs from mapping
        cands = [str(x["pdb_id"]).upper() for x in mp.get(eid, []) if x.get("pdb_id")]
        # dedupe preserve order
        seen = set(); cands = [c for c in cands if not (c in seen or seen.add(c))]
        matched_struct = None
        for pdb in cands:
            pp = os.path.join(pdbdir, f"{pdb}.pdb")
            if not os.path.exists(pp):
                continue
            if pp not in cache_chains:
                try:
                    cache_chains[pp] = parse_pdb_chains(pp)
                except Exception:
                    cache_chains[pp] = {}
            chains = cache_chains[pp]
            mt = match_chain(chains, seq)
            if mt is not None:
                matched_struct = (pdb, mt)
                break
        if matched_struct is None:
            unmatched_struct += 1
            continue
        pdb, (ch, off, residues) = matched_struct
        positions = r["positions"]; values = np.array(r["values"], dtype=float)
        us_map = bond_vectors(residues, positions)
        idx = [i for i, pos in enumerate(positions) if pos in us_map]
        if len(idx) < 10:
            unmatched_geom += 1
            continue
        matched += 1
        us = np.stack([us_map[positions[i]] for i in idx])
        y = values[idx]
        X = design_matrix(us)
        # in-sample
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred_in = X @ coef
        m_in = r2m(pred_in, y)
        # 5-fold cross-validation over residues (deterministic fold assignment)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(y))
        pred_cv = np.zeros_like(y)
        for k in range(kfold):
            te_mask = np.zeros(len(y), dtype=bool)
            te_mask[perm[k::kfold]] = True
            tr_mask = ~te_mask
            if tr_mask.sum() < 6 or te_mask.sum() < 1:
                continue
            coef_k, *_ = np.linalg.lstsq(X[tr_mask], y[tr_mask], rcond=None)
            pred_cv[te_mask] = X[te_mask] @ coef_k
        m_cv = r2m(pred_cv, y)
        pooled_ins["p"].extend(pred_in.tolist()); pooled_ins["e"].extend(y.tolist())
        pooled_cv["p"].extend(pred_cv.tolist()); pooled_cv["e"].extend(y.tolist())
        per_list.append({"entry_id": eid, "list_id": r.get("list_id"), "seq_len": r["length"], "n": int(len(y)),
                         "pdb": pdb, "chain": ch, "offset": int(off), "in_sample": m_in, "cv5": m_cv})
    res = {
        "n_lists_used": matched, "n_lists_total": len(lists), "unmatched_structure": unmatched_struct,
        "unmatched_geometry": unmatched_geom,
        "in_sample": r2m(pooled_ins["p"], pooled_ins["e"]),
        "cv5": r2m(pooled_cv["p"], pooled_cv["e"]),
        "median_per_list_in_sample_r": float(np.nanmedian([x["in_sample"]["r"] for x in per_list if x["in_sample"]])),
        "median_per_list_cv5_r": float(np.nanmedian([x["cv5"]["r"] for x in per_list if x["cv5"]])),
    }
    outdir = os.path.join(base, "results", "rdc_tensor")
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    json.dump(per_list, open(os.path.join(outdir, "per_list.json"), "w"), indent=1)
    np.savez(os.path.join(outdir, "predictions.npz"),
             pred_in=np.array(pooled_ins["p"]), exp_in=np.array(pooled_ins["e"]),
             pred_cv=np.array(pooled_cv["p"]), exp_cv=np.array(pooled_cv["e"]))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, (pp, ee, m, title) in zip(axes,
                [(np.array(pooled_ins["p"]), np.array(pooled_ins["e"]), r2m(pooled_ins["p"], pooled_ins["e"]), "In-sample tensor fit"),
                 (np.array(pooled_cv["p"]), np.array(pooled_cv["e"]), r2m(pooled_cv["p"], pooled_cv["e"]), "5-fold cross-validated tensor fit")]):
            ax.scatter(ee, pp, s=6, alpha=0.25, c="#2b6cb0", edgecolors="none", rasterized=True)
            lo, hi = np.percentile(ee, 0.5), np.percentile(ee, 99.5)
            ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
            ax.set_xlabel("Experimental 1DNH RDC [Hz]")
            ax.set_ylabel("Predicted RDC [Hz]")
            ax.set_title(f"{title}\nr = {m['r']:.3f}, MAE = {m['MAE']:.2f} Hz, N = {m['n']}")
            ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "fig_rdc_tensor_scatter.png"), dpi=200, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print("plot failed", repr(e))
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--phase", default="all", choices=["map", "download", "fit", "all"])
    args = ap.parse_args()
    if args.phase in ("map", "all"):
        phase_map(args.base)
    if args.phase in ("download", "all"):
        phase_download(args.base)
    if args.phase in ("fit", "all"):
        phase_fit(args.base)


if __name__ == "__main__":
    main()
