"""Build QC-filtered tidy datasets for BMRB 15N relaxation / order parameters / RDC.

Reads parsed jsonl from fetch_parse_bmrb.py and outputs:
  data/processed/relaxation_lists.jsonl
  data/processed/rdc_lists.jsonl
  data/processed/qc_report.json
  data/processed/qc_summary.txt
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z",
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H",
    "HSP": "H", "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E",
    "LYN": "K", "ARN": "R",
}

T1_TYPE = {
    "heteronucl_T1_relaxation": "R1",
    "heteronucl_T2_relaxation": "R2",
    "heteronucl_T1rho_relaxation": "R1rho",
    "heteronucl_NOEs": "NOE",
    "order_parameters": "S2",
}

# physical acceptance ranges for normalized targets
RANGES = {
    "R1": (0.05, 15.0),
    "R2": (0.5, 150.0),
    "R1rho": (0.5, 200.0),
    "NOE": (-1.5, 1.5),
    "S2": (0.0, 1.1),
}


def conv_rate(v, u):
    """Convert time/rate value to rate in s^-1."""
    if v is None or u is None:
        return None
    u = str(u).strip().lower()
    if u in ("s",):
        return 1.0 / v if v != 0 else None
    if u in ("ms",):
        return 1000.0 / v if v != 0 else None
    if u in ("us", "µs", "usec"):
        return 1e6 / v if v != 0 else None
    if u in ("ns",):
        return 1e9 / v if v != 0 else None
    if u in ("s-1", "s^-1", "hz", "/s", "1/s"):
        return v
    if u in ("ms-1", "ms^-1", "/ms", "1/ms"):
        return v * 1000.0
    return None


def norm_field(f):
    if f is None:
        return None
    try:
        f = float(f)
    except Exception:
        return None
    if f > 2000:  # Hz was used instead of MHz
        f = f / 1e6
    if f < 50 or f > 1500:
        return None
    return f


def resolve_entity(meta, rec):
    ents = meta.get("entities", {})
    eid = rec.get("entity_id")
    e = ents.get(eid)
    if e is not None:
        return e
    if len(ents) == 1:
        return next(iter(ents.values()))
    return None


def canonical_rdc(rec):
    a1 = (rec.get("atom_id_1") or "").upper()
    a2 = (rec.get("atom_id_2") or "").upper()
    t1 = (rec.get("atom_type_1") or "").upper()
    t2 = (rec.get("atom_type_2") or "").upper()
    # normalize common hydrogen aliases
    def norm_atom(a, t):
        if a in ("HN", "H", "H1", "1H"):
            return "H"
        if a in ("HA", "HA2", "HA3"):
            return "HA"
        if a in ("N", "15N"):
            return "N"
        if a in ("C", "C'", "CO"):
            return "C"
        if a == "CA":
            return "CA"
        if a in ("CB",):
            return "CB"
        if a in ("C1'", "C1"):
            return "C1'"
        return a or t
    x = norm_atom(a1, t1)
    y = norm_atom(a2, t2)
    pair = tuple(sorted([x, y]))
    return x, y, pair


def quantiles(arr):
    if not len(arr):
        return None
    a = np.asarray(arr, dtype=float)
    qs = np.percentile(a, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return [round(float(x), 4) for x in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    pdir = os.path.join(base, "data", "parsed")
    outdir = os.path.join(base, "data", "processed")
    os.makedirs(outdir, exist_ok=True)

    meta = {}
    for line in open(os.path.join(pdir, "entry_meta.jsonl"), encoding="utf-8"):
        m = json.loads(line)
        meta[m["entry_id"]] = m

    reasons = Counter()
    qc = defaultdict(lambda: {"lists": 0, "entries": set(), "values": 0})

    # ---------------- relaxation ----------------
    out_relax = os.path.join(outdir, "relaxation_lists.jsonl")
    val_pool = defaultdict(list)
    field_by_type = defaultdict(Counter)
    temp_by_type = defaultdict(Counter)
    unit_by_type = defaultdict(Counter)
    entries_by_type = defaultdict(set)
    seq_by_type = defaultdict(set)
    n_lists_total = 0

    with open(out_relax, "w", encoding="utf-8") as fout:
        for line in open(os.path.join(pdir, "relaxation.jsonl"), encoding="utf-8"):
            x = json.loads(line)
            n_lists_total += 1
            rtype = x["type"]
            target = T1_TYPE[rtype]
            eid = x["entry_id"]
            m = meta.get(eid, {})
            field = norm_field(x.get("field_1H_MHz"))
            temp = x.get("temperature_K")
            units_raw = x.get("units_raw")
            reasons[(target, "units_raw:" + str(units_raw))] += 1

            by_pos = {}
            for r in x["records"]:
                reasons[(target, "raw")] += 1
                ent = resolve_entity(m, r)
                if ent is None:
                    reasons[(target, "no_entity")] += 1
                    continue
                pt = ent.get("polymer_type") or ""
                if "polypeptide" not in pt.lower():
                    reasons[(target, "not_protein")] += 1
                    continue
                ci = r.get("comp_index")
                if ci is None or ci < 1 or ci > ent["length"]:
                    reasons[(target, "comp_index_oob")] += 1
                    continue
                aa = ent["seq"][ci - 1]
                cid = r.get("comp_id")
                if cid and AA3TO1.get(str(cid).upper(), "X") != aa:
                    reasons[(target, "comp_mismatch")] += 1
                    continue
                # atom filters
                if target == "NOE":
                    a1 = (r.get("atom_id_1") or r.get("atom_id") or "").upper()
                    a2 = (r.get("atom_id_2") or r.get("atom_id") or "").upper()
                    iso1 = r.get("isotope_1")
                    iso2 = r.get("isotope_2")
                    n1 = (a1 == "N" and iso1 in (None, "15"))
                    n2 = (a2 == "N" and iso2 in (None, "15"))
                    h1 = (a1 in ("H", "HN") and iso1 in (None, "1"))
                    h2 = (a2 in ("H", "HN") and iso2 in (None, "1"))
                    if not ((n1 and h2) or (n2 and h1)):
                        reasons[(target, "not_NH")] += 1
                        continue
                else:
                    if r.get("atom_id") != "N":
                        reasons[(target, "not_N")] += 1
                        continue
                    if r.get("isotope") not in (None, "15"):
                        reasons[(target, "not_15N")] += 1
                        continue
                val = r.get("val")
                if val is None:
                    continue
                if target in ("R1", "R2", "R1rho"):
                    val = conv_rate(val, units_raw)
                    if val is None:
                        reasons[(target, "unit_unknown")] += 1
                        continue
                lo, hi = RANGES[target]
                if not (lo <= val <= hi):
                    reasons[(target, "range")] += 1
                    continue
                err = r.get("err")
                if err is not None and (err < 0 or err > 5 * (hi - lo)):
                    err = None
                pos = ci - 1
                if pos not in by_pos:
                    by_pos[pos] = {"vals": [], "errs": []}
                by_pos[pos]["vals"].append(float(val))
                if err is not None:
                    by_pos[pos]["errs"].append(float(err))

            if not by_pos:
                reasons[(target, "empty_after_filter")] += 1
                continue
            positions = sorted(by_pos)
            values = [float(np.mean(by_pos[p]["vals"])) for p in positions]
            errors = [float(np.sqrt(np.mean(np.square(by_pos[p]["errs"])))) if by_pos[p]["errs"] else None for p in positions]
            # representative entity seq
            ent0 = resolve_entity(m, x["records"][0]) if x["records"] else None
            seq = ent0["seq"] if ent0 else None
            if len(by_pos) < 3:
                reasons[(target, "too_few_points")] += 1
                continue
            rec = {
                "entry_id": eid,
                "data_type": rtype,
                "target": target,
                "saveframe": x.get("saveframe"),
                "list_id": x.get("list_id"),
                "entity_id": ent0["entity_id"] if ent0 else None,
                "seq": seq,
                "length": len(seq) if seq else None,
                "field_MHz": field,
                "temperature_K": temp,
                "units_raw": units_raw,
                "val_type": x.get("val_type"),
                "coherence_type": x.get("coherence_type"),
                "positions": positions,
                "values": values,
                "errors": errors,
                "n_values": len(positions),
                "has_field": field is not None,
                "has_temp": temp is not None,
            }
            fout.write(json.dumps(rec) + "\n")
            st = qc[target]
            st["lists"] += 1
            st["entries"].add(eid)
            st["values"] += len(positions)
            val_pool[target].extend(values)
            field_by_type[target][round(field / 10) * 10 if field else None] += 1
            temp_by_type[target][round(temp) if temp else None] += 1
            unit_by_type[target][str(units_raw)] += 1
            entries_by_type[target].add(eid)
            if seq:
                seq_by_type[target].add(seq)

    # ---------------- RDC ----------------
    out_rdc = os.path.join(outdir, "rdc_lists.jsonl")
    rdc_reasons = Counter()
    rdc_qc = {"lists": 0, "entries": set(), "values": 0}
    rdc_by_pair = defaultdict(lambda: {"lists": 0, "values": 0, "entries": set()})
    rdc_val_pool = defaultdict(list)
    rdc_fields = Counter()
    with open(out_rdc, "w", encoding="utf-8") as fout:
        for line in open(os.path.join(pdir, "rdc.jsonl"), encoding="utf-8"):
            x = json.loads(line)
            eid = x["entry_id"]
            m = meta.get(eid, {})
            field = norm_field(x.get("field_1H_MHz"))
            temp = x.get("temperature_K")
            by_key = {}
            for r in x["records"]:
                rdc_reasons["raw"] += 1
                ent = resolve_entity(m, r)
                if ent is None:
                    rdc_reasons["no_entity"] += 1
                    continue
                pt = ent.get("polymer_type") or ""
                if "polypeptide" not in pt.lower():
                    rdc_reasons["not_protein"] += 1
                    continue
                ci = r.get("comp_index")
                if ci is None or ci < 1 or ci > ent["length"]:
                    rdc_reasons["comp_index_oob"] += 1
                    continue
                aa = ent["seq"][ci - 1]
                cid = r.get("comp_id")
                if cid and AA3TO1.get(str(cid).upper(), "X") != aa:
                    rdc_reasons["comp_mismatch"] += 1
                    continue
                val = r.get("val")
                if val is None:
                    continue
                if abs(val) > 150.0:
                    rdc_reasons["range"] += 1
                    continue
                x1, x2, pair = canonical_rdc(r)
                err = r.get("err")
                if err is not None and (err < 0 or err > 50):
                    err = None
                key = (pair, r.get("rdc_code"))
                if key not in by_key:
                    by_key[key] = {"vals": [], "errs": [], "xs": []}
                by_key[key]["vals"].append(float(val))
                by_key[key]["xs"].append(x1)
                if err is not None:
                    by_key[key]["errs"].append(float(err))
            if not by_key:
                rdc_reasons["empty_after_filter"] += 1
                continue
            # one output record per (list, pair, code)
            ent0 = resolve_entity(m, x["records"][0]) if x["records"] else None
            seq = ent0["seq"] if ent0 else None
            for (pair, code), d in by_key.items():
                if len(d["vals"]) < 3:
                    rdc_reasons["too_few_points"] += 1
                    continue
                # group positions? just store records as flat arrays with pos info needed; RDC canonical uses positions from records
                # we need positions per key; re-extract in second loop below instead
            # simpler: rebuild with positions
            by_key_pos = {}
            for r in x["records"]:
                ent = resolve_entity(m, r)
                if ent is None:
                    continue
                if "polypeptide" not in (ent.get("polymer_type") or "").lower():
                    continue
                ci = r.get("comp_index")
                if ci is None or ci < 1 or ci > ent["length"]:
                    continue
                aa = ent["seq"][ci - 1]
                cid = r.get("comp_id")
                if cid and AA3TO1.get(str(cid).upper(), "X") != aa:
                    continue
                val = r.get("val")
                if val is None or abs(val) > 150.0:
                    continue
                x1, x2, pair = canonical_rdc(r)
                code = r.get("rdc_code")
                err = r.get("err")
                if err is not None and (err < 0 or err > 50):
                    err = None
                key = (pair, code)
                d = by_key_pos.setdefault(key, {})
                pos = ci - 1
                if pos not in d:
                    d[pos] = {"vals": [], "errs": [], "x1": [], "x2": []}
                d[pos]["vals"].append(float(val))
                d[pos]["x1"].append(x1)
                d[pos]["x2"].append(x2)
                if err is not None:
                    d[pos]["errs"].append(float(err))
            for (pair, code), d in by_key_pos.items():
                positions = sorted(d)
                if len(positions) < 3:
                    rdc_reasons["too_few_points"] += 1
                    continue
                values = [float(np.mean(d[p]["vals"])) for p in positions]
                errors = [float(np.sqrt(np.mean(np.square(d[p]["errs"])))) if d[p]["errs"] else None for p in positions]
                pair_name = "-".join(pair)
                rec = {
                    "entry_id": eid,
                    "data_type": "RDC",
                    "target": "RDC",
                    "rdc_pair": pair_name,
                    "rdc_code": code,
                    "saveframe": x.get("saveframe"),
                    "list_id": x.get("list_id"),
                    "entity_id": ent0["entity_id"] if ent0 else None,
                    "seq": seq,
                    "length": len(seq) if seq else None,
                    "field_MHz": field,
                    "temperature_K": temp,
                    "positions": positions,
                    "values": values,
                    "errors": errors,
                    "n_values": len(positions),
                    "has_field": field is not None,
                    "has_temp": temp is not None,
                }
                fout.write(json.dumps(rec) + "\n")
                rdc_qc["lists"] += 1
                rdc_qc["entries"].add(eid)
                rdc_qc["values"] += len(positions)
                rdc_by_pair[pair_name]["lists"] += 1
                rdc_by_pair[pair_name]["values"] += len(positions)
                rdc_by_pair[pair_name]["entries"].add(eid)
                rdc_val_pool[pair_name].extend(values)
                rdc_fields[round(field / 10) * 10 if field else None] += 1

    # ---------------- report ----------------
    report = {
        "relaxation": {},
        "rdc": {},
        "reasons_relaxation": {f"{k[0]}|{k[1]}": v for k, v in reasons.items()},
        "reasons_rdc": dict(rdc_reasons),
        "n_relaxation_lists_total": n_lists_total,
    }
    for t in ["R1", "R2", "R1rho", "NOE", "S2"]:
        st = qc[t]
        report["relaxation"][t] = {
            "lists": st["lists"],
            "entries": len(st["entries"]),
            "values": st["values"],
            "unique_sequences": len(seq_by_type[t]),
            "value_quantiles": quantiles(val_pool[t]),
            "fields": dict(field_by_type[t].most_common(15)),
            "temps": dict(temp_by_type[t].most_common(15)),
            "units": dict(unit_by_type[t].most_common(10)),
        }
    report["rdc"] = {
        "lists": rdc_qc["lists"],
        "entries": len(rdc_qc["entries"]),
        "values": rdc_qc["values"],
        "pairs": {
            k: {"lists": v["lists"], "values": v["values"], "entries": len(v["entries"]),
                "quantiles": quantiles(rdc_val_pool[k])}
            for k, v in sorted(rdc_by_pair.items(), key=lambda kv: -kv[1]["values"])
        },
        "fields": dict(rdc_fields.most_common(15)),
    }
    # overlap with J dataset if available
    jpath = os.path.join(base, "..", "bmrb_J3_datas.jsonl")
    if os.path.exists(jpath):
        jids = set()
        for line in open(jpath, encoding="utf-8"):
            jids.add(str(json.loads(line)["entry_id"]))
        report["overlap_with_J_entries"] = {
            t: len(entries_by_type[t] & jids) for t in ["R1", "R2", "R1rho", "NOE", "S2"]
        }
        report["overlap_with_J_entries"]["RDC"] = len(rdc_qc["entries"] & jids)

    json.dump(report, open(os.path.join(outdir, "qc_report.json"), "w"), indent=2)
    txt = json.dumps(report, indent=2)
    open(os.path.join(outdir, "qc_summary.txt"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
