"""Fetch and parse BMRB entries with NMR relaxation and RDC data.

Phases:
  lists    - enumerate entry IDs per data type via BMRB API get_all_values_for_tag
  download - download entry JSON for the union of entry IDs (resumable)
  parse    - parse downloaded entries into relaxation.jsonl / rdc.jsonl / entry_meta.jsonl
  stats    - summarize parsed datasets
  all      - lists -> download -> parse -> stats

Usage:
  python fetch_parse_bmrb.py --base . --phase all
"""
import argparse
import gzip
import json
import os
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict

import requests
from requests.adapters import HTTPAdapter

API = "https://api.bmrb.io/v2"
HEADERS = {"Application": "BMRB-J-RDC-Relaxation-Extension/1.0"}

# tag -> short data type name
TAG_ENUM = {
    "T1.Val": "T1",
    "T2.T2_val": "T2",
    "Heteronucl_NOE.Val": "Heteronucl_NOE",
    "Order_param.Order_param_val": "Order_param",
    "T1rho.T1rho_val": "T1rho",
    "RDC.Val": "RDC",
}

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

RELAX_SAVEFRAMES = {
    "heteronucl_T1_relaxation": {
        "loop": "_T1", "val": "Val", "err": "Val_err",
        "units_tag": "T1_val_units",
        "tags_of_interest": ["T1_coherence_type", "Spectrometer_frequency_1H",
                             "T1_val_units", "Sample_condition_list_ID"],
    },
    "heteronucl_T2_relaxation": {
        "loop": "_T2", "val": "T2_val", "err": "T2_val_err",
        "units_tag": "T2_val_units",
        "tags_of_interest": ["T2_coherence_type", "Spectrometer_frequency_1H",
                             "T2_val_units", "Sample_condition_list_ID"],
    },
    "heteronucl_NOEs": {
        "loop": "_Heteronucl_NOE", "val": "Val", "err": "Val_err",
        "units_tag": None,
        "tags_of_interest": ["Heteronuclear_NOE_val_type",
                             "Spectrometer_frequency_1H",
                             "Sample_condition_list_ID"],
    },
    "heteronucl_T1rho_relaxation": {
        "loop": "_T1rho", "val": "T1rho_val", "err": "T1rho_val_err",
        "units_tag": "T1rho_val_units",
        "tags_of_interest": ["Spectrometer_frequency_1H",
                             "T1rho_val_units", "Sample_condition_list_ID"],
    },
    "order_parameters": {
        "loop": "_Order_param", "val": "Order_param_val",
        "err": "Order_param_val_fit_err",
        "units_tag": None,
        "tags_of_interest": ["Spectrometer_frequency_1H",
                             "Rex_field_strength",
                             "Sample_condition_list_ID"],
    },
}


def make_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def get_json(session, url, timeout=120, retries=4):
    last = None
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (403, 429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + 1)
                last = f"HTTP {r.status_code}"
                continue
            return None
        except Exception as e:
            last = repr(e)
            time.sleep(2 ** attempt + 1)
    print(f"  [warn] failed {url}: {last}", flush=True)
    return None


def phase_lists(base, force=False):
    out = os.path.join(base, "data", "raw", "entries_by_type.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and not force:
        d = json.load(open(out))
        print(f"[lists] cached {out}: " + ", ".join(f"{k}={len(v)}" for k, v in d.items()))
        return d
    s = make_session()
    result = {}
    for tag, short in TAG_ENUM.items():
        url = f"{API}/search/get_all_values_for_tag/{tag}"
        for attempt in range(3):
            d = get_json(s, url, timeout=240)
            if d is not None:
                ids = sorted(d.keys(), key=lambda x: (len(str(x)), str(x)))
                result[short] = ids
                print(f"[lists] {short} ({tag}): entries={len(ids)}, values={sum(len(v) for v in d.values())}", flush=True)
                break
            time.sleep(3)
        else:
            print(f"[lists] FAILED {short}", flush=True)
    union = sorted(set().union(*[set(v) for v in result.values()]), key=lambda x: int(x) if str(x).isdigit() else str(x))
    result["_union"] = union
    json.dump(result, open(out, "w"), indent=2)
    print(f"[lists] union={len(union)} -> {out}")
    return result


def phase_download(base, max_entries=None, workers=8):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lists = json.load(open(os.path.join(base, "data", "raw", "entries_by_type.json")))
    union = lists["_union"]
    outdir = os.path.join(base, "data", "raw", "entry_json")
    os.makedirs(outdir, exist_ok=True)
    s = make_session()
    todo = []
    for eid in union:
        p = os.path.join(outdir, f"{eid}.json")
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            continue
        todo.append(eid)
    if max_entries:
        todo = todo[:max_entries]
    print(f"[download] total={len(union)}, to_download={len(todo)}, workers={workers}", flush=True)

    tls = threading.local()

    def get_session():
        if not hasattr(tls, "s"):
            tls.s = make_session()
        return tls.s

    def fetch_one(eid):
        p = os.path.join(outdir, f"{eid}.json")
        d = get_json(get_session(), f"{API}/entry/{eid}", timeout=180)
        if d is None:
            return eid, False
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, p)
        return eid, True

    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, eid) for eid in todo]
        for i, fut in enumerate(as_completed(futs)):
            eid, good = fut.result()
            if good:
                ok += 1
            else:
                fail += 1
                print(f"[download] FAILED {eid}", flush=True)
            if ok + fail == 1 or (ok + fail) % 25 == 0:
                dt = time.time() - t0
                print(f"[download] done={ok+fail}/{len(todo)} ok={ok} fail={fail} rate={(ok+fail)/max(dt,1e-6):.1f}/s", flush=True)
    total_local = len([f for f in os.listdir(outdir) if f.endswith(".json")])
    print(f"[download] finished ok={ok} fail={fail} total_local={total_local}", flush=True)


def sf_tags_to_dict(sf):
    tags = sf.get("tags")
    if isinstance(tags, dict):
        return dict(tags)
    d = {}
    if isinstance(tags, list):
        for item in tags:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                d[str(item[0])] = item[1]
    return d


def clean_val(v):
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        if v in (".", "?", ""):
            return None
    return v


def to_float(v):
    v = clean_val(v)
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def parse_entities_from_sf(sf, sf_tags):
    """Return dict entity_id -> entity info for one entity saveframe."""
    default_id = str(clean_val(sf_tags.get("ID", "")) or "")
    polymer_type = clean_val(sf_tags.get("Polymer_type")) or ""
    name = clean_val(sf_tags.get("Name")) or ""
    rows_by_entity = defaultdict(list)
    loops = sf.get("loops", [])
    seq_loop = next((lp for lp in loops if lp.get("category") == "_Entity_poly_seq"), None)
    comp_index_loop = next((lp for lp in loops if lp.get("category") == "_Entity_comp_index"), None)

    if seq_loop is not None:
        cols = [str(c) for c in seq_loop.get("tags", [])]
        def ci(name_, default=None):
            return cols.index(name_) if name_ in cols else default
        i_mon = ci("Mon_ID")
        i_num = ci("Num")
        i_ci = ci("Comp_index_ID")
        i_ent = ci("Entity_ID")
        if i_mon is not None:
            for row in seq_loop.get("data", []):
                mon = clean_val(row[i_mon])
                if mon is None:
                    continue
                num = clean_val(row[i_num]) if i_num is not None else None
                cidx = clean_val(row[i_ci]) if i_ci is not None else num
                eid = str(clean_val(row[i_ent])) if i_ent is not None else default_id
                if cidx is None:
                    cidx = str(len(rows_by_entity[eid]) + 1)
                rows_by_entity[eid].append((cidx, num, str(mon)))
    elif comp_index_loop is not None:
        cols = [str(c) for c in comp_index_loop.get("tags", [])]
        def ci2(name_, default=None):
            return cols.index(name_) if name_ in cols else default
        i_comp = ci2("Comp_ID")
        i_ci = ci2("ID")
        i_auth = ci2("Auth_seq_ID")
        i_ent = ci2("Entity_ID")
        if i_comp is not None:
            for row in comp_index_loop.get("data", []):
                comp = clean_val(row[i_comp])
                if comp is None:
                    continue
                cidx = clean_val(row[i_ci]) if i_ci is not None else str(len(rows_by_entity[default_id]) + 1)
                eid = str(clean_val(row[i_ent])) if i_ent is not None else default_id
                rows_by_entity[eid].append((str(cidx), None, str(comp)))

    if not rows_by_entity:
        one = clean_val(sf_tags.get("Polymer_seq_one_letter_code") or sf_tags.get("Polymer_seq_one_letter_code_can"))
        if one:
            seq = "".join(str(one).split())
            return {default_id: {"entity_id": default_id, "name": name, "polymer_type": polymer_type,
                                 "length": len(seq), "seq": seq, "auth_map": {}}}
        return {}

    # auth map from comp index loop
    auth_map = {}
    if comp_index_loop is not None:
        cols = [str(c) for c in comp_index_loop.get("tags", [])]
        i_ci = cols.index("ID") if "ID" in cols else None
        i_auth = cols.index("Auth_seq_ID") if "Auth_seq_ID" in cols else None
        if i_ci is not None and i_auth is not None:
            for row in comp_index_loop.get("data", []):
                auth_map[str(clean_val(row[i_ci]))] = clean_val(row[i_auth])

    out = {}
    for eid, rows in rows_by_entity.items():
        rows_sorted = sorted(rows, key=lambda r: int(r[0]) if str(r[0]).isdigit() else 0)
        seq = "".join(AA3TO1.get(str(r[2]).upper(), "X") for r in rows_sorted)
        out[eid] = {"entity_id": eid, "name": name, "polymer_type": polymer_type,
                    "length": len(seq), "seq": seq, "auth_map": auth_map}
    return out


def parse_entry(path):
    raw = json.load(open(path, encoding="utf-8"))
    eid, entry = next(iter(raw.items()))
    saveframes = entry.get("saveframes", [])
    sf_by_cat = defaultdict(list)
    for sf in saveframes:
        sf_by_cat[sf.get("category")].append(sf)

    # sequences per entity
    entities = {}
    for sf in sf_by_cat.get("entity", []):
        tags = sf_tags_to_dict(sf)
        entities.update(parse_entities_from_sf(sf, tags))

    # sample conditions: list_id -> dict of variable->value/units
    sample_conditions = {}
    for sf in sf_by_cat.get("sample_conditions", []):
        tags = sf_tags_to_dict(sf)
        sc_id = str(clean_val(tags.get("ID", "")) or "")
        cond = {}
        for lp in sf.get("loops", []):
            if lp.get("category") == "_Sample_condition_variable":
                cols = [str(c) for c in lp.get("tags", [])]
                i_type = cols.index("Type") if "Type" in cols else None
                i_val = cols.index("Val") if "Val" in cols else None
                i_unit = cols.index("Val_units") if "Val_units" in cols else None
                i_sc = cols.index("Sample_condition_list_ID") if "Sample_condition_list_ID" in cols else None
                for row in lp.get("data", []):
                    if i_type is None or i_val is None:
                        continue
                    t = str(clean_val(row[i_type]) or "").lower()
                    v = clean_val(row[i_val])
                    u = clean_val(row[i_unit]) if i_unit is not None else None
                    sc = str(clean_val(row[i_sc])) if i_sc is not None else sc_id
                    key = (sc, t)
                    cond[key] = {"val": v, "units": u}
        sample_conditions[sc_id] = cond

    def get_temp(sf_tags):
        sc = clean_val(sf_tags.get("Sample_condition_list_ID"))
        if sc is None:
            return None
        sc = str(sc)
        cond = sample_conditions.get(sc, {})
        for (sck, tname), tv in cond.items():
            if sck == sc and "temperature" in tname:
                v = to_float(tv["val"])
                if v is None:
                    return None
                u = (tv["units"] or "").strip().lower()
                if u in ("c", "°c", "degc", "celsius"):
                    v += 273.15
                elif u == "f":
                    v = (v - 32) * 5.0 / 9.0 + 273.15
                return v
        return None

    def get_cond_details(sf_tags):
        sc = clean_val(sf_tags.get("Sample_condition_list_ID"))
        if sc is None:
            return {}
        sc = str(sc)
        out = {}
        for (sck, tname), tv in sample_conditions.get(sc, {}).items():
            if sck == sc:
                out[tname] = tv
        return out

    relax_lists = []
    for cat, cfg in RELAX_SAVEFRAMES.items():
        for sf in sf_by_cat.get(cat, []):
            tags = sf_tags_to_dict(sf)
            list_id = clean_val(tags.get("ID"))
            field = to_float(tags.get("Spectrometer_frequency_1H"))
            units_raw = clean_val(tags.get(cfg["units_tag"])) if cfg["units_tag"] else None
            temp = get_temp(tags)
            loop = None
            for lp in sf.get("loops", []):
                if lp.get("category") == cfg["loop"]:
                    loop = lp
                    break
            if loop is None:
                continue
            cols = [str(c) for c in loop.get("tags", [])]
            col_idx = {c: i for i, c in enumerate(cols)}
            recs = []
            for row in loop.get("data", []):
                def g(name):
                    i = col_idx.get(name)
                    return clean_val(row[i]) if i is not None and i < len(row) else None
                base_sfx = "" if "Comp_index_ID" in col_idx else "_1"
                comp_index = g("Comp_index_ID" + base_sfx)
                entity_id = g("Entity_ID" + base_sfx)
                if entity_id is None:
                    entity_id = g("Entity_assembly_ID" + base_sfx)
                val_raw = to_float(row[col_idx[cfg["val"]]]) if cfg["val"] in col_idx else None
                err_raw = to_float(row[col_idx[cfg["err"]]]) if cfg["err"] in col_idx else None
                if "Atom_ID" in col_idx:
                    atom_id = g("Atom_ID")
                    atom_type = g("Atom_type")
                    isotope = g("Atom_isotope_number")
                    atom_id_1 = atom_type_1 = isotope_1 = None
                else:
                    suffix = "2" if "Atom_ID_2" in col_idx else "1"
                    atom_id = g(f"Atom_ID_{suffix}")
                    atom_type = g(f"Atom_type_{suffix}")
                    isotope = g(f"Atom_isotope_number_{suffix}")
                    atom_id_1 = g("Atom_ID_1")
                    atom_type_1 = g("Atom_type_1")
                    isotope_1 = g("Atom_isotope_number_1")
                asm_id = g("Entity_assembly_ID" + base_sfx)
                seq_id = g("Seq_ID" + base_sfx)
                rec = {
                    "entity_id": str(entity_id) if entity_id is not None else None,
                    "entity_assembly_id": str(asm_id) if asm_id is not None else None,
                    "comp_index": int(comp_index) if str(comp_index).isdigit() else None,
                    "seq_id": int(seq_id) if str(seq_id).isdigit() else None,
                    "comp_id": g("Comp_ID" + base_sfx),
                    "atom_id": atom_id,
                    "atom_type": atom_type,
                    "isotope": isotope,
                    "atom_id_1": atom_id_1,
                    "atom_type_1": atom_type_1,
                    "isotope_1": isotope_1,
                    "auth_seq_id": g("Auth_seq_ID" + base_sfx),
                    "auth_comp_id": g("Auth_comp_ID" + base_sfx),
                    "auth_atom_id": g("Auth_atom_ID" + base_sfx),
                    "val": val_raw,
                    "err": err_raw,
                }
                # prefer atom 1-like names only for RDC; relaxation uses first atom group
                if rec["val"] is None:
                    continue
                recs.append(rec)
            relax_lists.append({
                "type": cat,
                "saveframe": sf.get("name"),
                "list_id": str(list_id) if list_id is not None else None,
                "field_1H_MHz": field,
                "temperature_K": temp,
                "units_raw": str(units_raw) if units_raw is not None else None,
                "val_type": clean_val(tags.get("Heteronuclear_NOE_val_type")),
                "coherence_type": clean_val(tags.get("T1_coherence_type") or tags.get("T2_coherence_type") or tags.get("T1rho_coherence_type")),
                "details": clean_val(tags.get("Details")),
                "conditions": get_cond_details(tags),
                "n_records": len(recs),
                "records": recs,
            })

    rdc_lists = []
    for sf in sf_by_cat.get("RDCs", []):
        tags = sf_tags_to_dict(sf)
        list_id = clean_val(tags.get("ID"))
        field = to_float(tags.get("Spectrometer_frequency_1H"))
        temp = get_temp(tags)
        loop = None
        for lp in sf.get("loops", []):
            if lp.get("category") == "_RDC":
                loop = lp
                break
        if loop is None:
            continue
        cols = [str(c) for c in loop.get("tags", [])]
        col_idx = {c: i for i, c in enumerate(cols)}
        recs = []
        for row in loop.get("data", []):
            def g(name):
                i = col_idx.get(name)
                return clean_val(row[i]) if i is not None and i < len(row) else None
            val = to_float(row[col_idx["Val"]]) if "Val" in col_idx else None
            if val is None:
                continue
            ci = g("Comp_index_ID_1")
            rec = {
                "rdc_code": g("RDC_code"),
                "entity_id": str(g("Entity_ID_1")) if g("Entity_ID_1") is not None else None,
                "comp_index": int(ci) if str(ci).isdigit() else None,
                "seq_id": int(g("Seq_ID_1")) if str(g("Seq_ID_1")).isdigit() else None,
                "comp_id": g("Comp_ID_1"),
                "atom_id_1": g("Atom_ID_1"),
                "atom_type_1": g("Atom_type_1"),
                "isotope_1": g("Atom_isotope_number_1"),
                "atom_id_2": g("Atom_ID_2"),
                "atom_type_2": g("Atom_type_2"),
                "isotope_2": g("Atom_isotope_number_2"),
                "auth_seq_id": g("Auth_seq_ID_1"),
                "auth_comp_id": g("Auth_comp_ID_1"),
                "auth_atom_id_1": g("Auth_atom_ID_1"),
                "auth_atom_id_2": g("Auth_atom_ID_2"),
                "val": val,
                "err": to_float(row[col_idx["Val_err"]]) if "Val_err" in col_idx else None,
            }
            recs.append(rec)
        rdc_lists.append({
            "type": "RDC",
            "saveframe": sf.get("name"),
            "list_id": str(list_id) if list_id is not None else None,
            "field_1H_MHz": field,
            "temperature_K": temp,
            "conditions": get_cond_details(tags),
            "n_records": len(recs),
            "records": recs,
        })

    meta = {
        "entry_id": str(eid),
        "n_saveframes": len(saveframes),
        "categories": sorted(Counter(sf.get("category") for sf in saveframes).items()),
        "entities": entities,
        "n_relaxation_lists": len(relax_lists),
        "n_rdc_lists": len(rdc_lists),
    }
    return meta, relax_lists, rdc_lists


def phase_parse(base):
    indir = os.path.join(base, "data", "raw", "entry_json")
    outdir = os.path.join(base, "data", "parsed")
    os.makedirs(outdir, exist_ok=True)
    files = sorted(os.listdir(indir))
    files = [f for f in files if f.endswith(".json")]
    print(f"[parse] entries={len(files)}", flush=True)
    metas = []
    n_err = 0
    relax_out = os.path.join(outdir, "relaxation.jsonl")
    rdc_out = os.path.join(outdir, "rdc.jsonl")
    meta_out = os.path.join(outdir, "entry_meta.jsonl")
    with open(relax_out, "w", encoding="utf-8") as fr, open(rdc_out, "w", encoding="utf-8") as fd, open(meta_out, "w", encoding="utf-8") as fm:
        for i, fn in enumerate(files):
            p = os.path.join(indir, fn)
            try:
                meta, rl, rd = parse_entry(p)
            except Exception:
                n_err += 1
                print(f"[parse] ERROR {fn}:", traceback.format_exc(limit=2), flush=True)
                continue
            for x in rl:
                fr.write(json.dumps({"entry_id": meta["entry_id"], **x}) + "\n")
            for x in rd:
                fd.write(json.dumps({"entry_id": meta["entry_id"], **x}) + "\n")
            fm.write(json.dumps(meta) + "\n")
            metas.append(meta)
            if (i + 1) % 100 == 0:
                print(f"[parse] {i+1}/{len(files)} errors={n_err}", flush=True)
    print(f"[parse] done entries_parsed={len(metas)} errors={n_err}")


def phase_stats(base):
    pdir = os.path.join(base, "data", "parsed")
    stats = {}
    # relaxation
    by_type = defaultdict(lambda: {
        "n_lists": 0, "n_values": 0, "entries": set(), "fields": Counter(),
        "temps": Counter(), "units": Counter(), "atoms": Counter(), "isotopes": Counter(),
        "val_min": None, "val_max": None, "val_types": Counter(),
    })
    for line in open(os.path.join(pdir, "relaxation.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        st = by_type[x["type"]]
        st["n_lists"] += 1
        st["n_values"] += x["n_records"]
        st["entries"].add(x["entry_id"])
        f = x.get("field_1H_MHz")
        st["fields"][round(f) if f else None] += 1
        t = x.get("temperature_K")
        st["temps"][round(t) if t else None] += 1
        st["units"][x.get("units_raw")] += 1
        st["val_types"][x.get("val_type")] += 1
        for r in x["records"]:
            st["atoms"][(r.get("atom_id"), r.get("atom_type"), r.get("isotope"))] += 1
            v = r.get("val")
            if v is not None:
                st["val_min"] = v if st["val_min"] is None else min(st["val_min"], v)
                st["val_max"] = v if st["val_max"] is None else max(st["val_max"], v)
    for t, st in by_type.items():
        st2 = dict(st)
        st2["entries"] = len(st["entries"])
        for k in ("fields", "temps", "units", "atoms", "isotopes", "val_types"):
            st2[k] = st[k].most_common(12)
        stats[t] = st2
    # rdc
    rdc = {"n_lists": 0, "n_values": 0, "entries": set(), "codes": Counter(),
           "fields": Counter(), "temps": Counter(), "val_min": None, "val_max": None}
    for line in open(os.path.join(pdir, "rdc.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        rdc["n_lists"] += 1
        rdc["n_values"] += x["n_records"]
        rdc["entries"].add(x["entry_id"])
        f = x.get("field_1H_MHz")
        rdc["fields"][round(f) if f else None] += 1
        t = x.get("temperature_K")
        rdc["temps"][round(t) if t else None] += 1
        for r in x["records"]:
            rdc["codes"][r.get("rdc_code")] += 1
            v = r.get("val")
            if v is not None:
                rdc["val_min"] = v if rdc["val_min"] is None else min(rdc["val_min"], v)
                rdc["val_max"] = v if rdc["val_max"] is None else max(rdc["val_max"], v)
    rdc2 = dict(rdc)
    rdc2["entries"] = len(rdc["entries"])
    for k in ("codes", "fields", "temps"):
        rdc2[k] = rdc[k].most_common(20)
    stats["RDC"] = rdc2
    out = os.path.join(pdir, "stats.json")
    json.dump(stats, open(out, "w"), indent=2)
    print(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--phase", default="all", choices=["lists", "download", "parse", "stats", "all"])
    ap.add_argument("--max-entries", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.base, exist_ok=True)
    if args.phase in ("lists", "all"):
        phase_lists(args.base)
    if args.phase in ("download", "all"):
        phase_download(args.base, args.max_entries, args.workers)
    if args.phase in ("parse", "all"):
        phase_parse(args.base)
    if args.phase in ("stats", "all"):
        phase_stats(args.base)


if __name__ == "__main__":
    main()

