"""HTML-free AF2+Karplus baseline using AlphaFold DB structures (via UniProt)."""
import argparse, json, math, os, sys, time
import sys
import numpy as np
import requests
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from rdc_tensor_pipeline import parse_pdb_chains, match_chain

API = "https://api.bmrb.io/v2"
HEADERS = {"Application": "J-RDC-relaxation-extension/1.0"}


def dihedral(p1, p2, p3, p4):
    b1 = p2 - p1; b2 = p3 - p2; b3 = p4 - p3
    b2u = b2 / (np.linalg.norm(b2) + 1e-12)
    v = b1 - np.dot(b1, b2u) * b2u
    w = b3 - np.dot(b3, b2u) * b2u
    return float(np.degrees(np.arctan2(np.dot(np.cross(b2u, v), w), np.dot(v, w))))


def karplus(phi):
    t = np.radians(phi - 55.0)
    return float(7.90 * np.cos(t) ** 2 - 1.05 * np.cos(t) + 0.65)


def phi_from_residues(residues, pos):
    """residues: list aligned to sequence positions; each (key, dict N/CA/C/H)."""
    if pos <= 0 or pos >= len(residues):
        return None
    _, r = residues[pos]
    _, rp = residues[pos - 1]
    if any(r.get(k) is None for k in ("N", "CA", "C")) or rp.get("C") is None:
        return None
    return dihedral(rp["C"], r["N"], r["CA"], r["C"])


def get_ref_map(session):
    r = session.get(f"{API}/mappings/bmrb/uniprot?format=json&match_type=all", timeout=60)
    r.raise_for_status()
    out = {}
    for x in r.json():
        out[str(x["bmrb_id"])] = x.get("uniprot_ids") or []
    return out


def fetch_af2(session, acc, outdir):
    path = os.path.join(outdir, f"{acc}.pdb")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    try:
        r = session.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=30)
        if r.status_code != 200:
            return None
        arr = r.json()
        if not arr:
            return None
        url = arr[0].get("pdbUrl")
        if not url:
            return None
        rp = session.get(url, timeout=60)
        if rp.status_code == 200 and "ATOM" in rp.text:
            tmp = path + ".tmp"
            open(tmp, "w").write(rp.text)
            os.replace(tmp, path)
            return path
    except Exception:
        return None
    return None


def evaluate_struct(datas, pdb_for_entry, pdbdir):
    preds, exps, ids = [], [], []
    matched = []
    cache = {}
    for d in datas:
        eid = str(d["entry_id"])
        pdb = pdb_for_entry.get(eid)
        if not pdb:
            continue
        pp = os.path.join(pdbdir, f"{pdb}.pdb")
        if not os.path.exists(pp):
            continue
        if pp not in cache:
            try:
                cache[pp] = parse_pdb_chains(pp)
            except Exception:
                cache[pp] = {}
        mt = match_chain(cache[pp], d["seq"])
        if mt is None:
            continue
        ch, off, residues = mt
        ok = 0
        for pos, jexp in enumerate(d["j"]):
            if jexp <= 0:
                continue
            phi = phi_from_residues(residues, pos)
            if phi is None:
                continue
            preds.append(karplus(phi)); exps.append(float(jexp)); ids.append(eid)
            ok += 1
        if ok > 0:
            matched.append((eid, pdb, ch, off, ok))
    if not preds:
        return None
    preds = np.array(preds); exps = np.array(exps)
    from collections import defaultdict
    ps = defaultdict(lambda: ([], []))
    for p, e, eid in zip(preds, exps, ids):
        ps[eid][0].append(p); ps[eid][1].append(e)
    rs = [pearsonr(a, b)[0] for a, b in ps.values() if len(a) >= 3 and np.std(a) > 1e-12 and np.std(b) > 1e-12]
    return {
        "n_entries": len(ps), "n_points": int(len(preds)),
        "pearson_r": float(pearsonr(preds, exps)[0]), "MAE": float(mean_absolute_error(exps, preds)),
        "RMSE": float(math.sqrt(mean_squared_error(exps, preds))),
        "per_sample_r_mean": float(np.mean(rs)) if rs else None,
        "per_sample_r_median": float(np.median(rs)) if rs else None,
        "matched": matched,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    outdir = os.path.join(base, "results", "af2_baseline")
    pdbdir = os.path.join(base, "data", "af2_pdb")
    os.makedirs(outdir, exist_ok=True); os.makedirs(pdbdir, exist_ok=True)
    datas = [json.loads(l) for l in open(os.path.join(base, "bmrb_J3_datas.jsonl"), encoding="utf-8")]
    session = requests.Session(); session.headers.update(HEADERS)
    ref = get_ref_map(session)
    print(f"[af2] bmrb->uniprot entries={len(ref)}; dataset entries={len(datas)}", flush=True)
    pdb_for_entry = {}
    for i, d in enumerate(datas):
        eid = str(d["entry_id"])
        cands = ref.get(eid, [])
        for acc in cands:
            path = fetch_af2(session, acc, pdbdir)
            if path is None:
                continue
            try:
                chains = parse_pdb_chains(path)
            except Exception:
                continue
            if match_chain(chains, d["seq"]) is not None:
                pdb_for_entry[eid] = acc
                break
        if (i + 1) % 40 == 0:
            print(f"[af2] mapped {i+1}/{len(datas)} matched={len(pdb_for_entry)}", flush=True)
    print(f"[af2] entries with AF2 structure & sequence match={len(pdb_for_entry)}", flush=True)
    af2 = evaluate_struct(datas, pdb_for_entry, pdbdir)
    res = {"n_entries_with_af2": len(pdb_for_entry), "af2": af2}
    # apples-to-apples experimental PDB baseline on same AF2-matched entries
    pdbmap_path = os.path.join(base, "bmrb_to_pdb.json")
    if os.path.exists(pdbmap_path):
        mp = json.load(open(pdbmap_path))
        exp_map = {eid: pid for eid, pid in mp.items() if str(eid) in pdb_for_entry}
        expdir = os.path.join(base, "pdb_experimental")
        res["exp_pdb_same_subset"] = evaluate_struct(datas, exp_map, expdir)
    json.dump(res, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    for k in ["af2", "exp_pdb_same_subset"]:
        v = res.get(k)
        if v:
            print(k, {kk: round(v[kk], 4) if isinstance(v[kk], float) else v[kk] for kk in
                      ["n_entries", "n_points", "pearson_r", "MAE", "RMSE", "per_sample_r_mean"]})


if __name__ == "__main__":
    main()
