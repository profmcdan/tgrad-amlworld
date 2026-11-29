"""Evasion attacks on the cycle features (AMLworld development sets), for Paper 5.

Threat model. The detector is trained, standardised and thresholded on the clean training
snapshot, exactly as in scripts/ibm_aml_combine.py. A launderer who knows how the cycle
features work changes only future behaviour: the transfers of the CYCLE laundering attempts
that fall in the test window (t >= T2). Every other transaction is untouched. Four attacks:

  reorder     reverse the time order of each attempt's test-window hops, so funds go round
              the loop against the clock (the closing mule pre-funds the payment). The
              transfer graph, hence every closed-walk count, is unchanged; time-respecting
              cycles are broken.
  lengthen    replace each test-window hop u -> v by a chain u -> m1 -> ... -> v through new
              mule accounts, with the fewest mules per hop that make the whole cycle longer
              than 12, the cap of both monitors. Same amounts, formats and minute as the hop.
  camouflage  every account on an attacked attempt makes 5 transfers to and receives 5 from
              random accounts active in the test window, at random test times, with amounts
              and formats drawn from the test window (cover traffic, labelled licit).
  combined    all three.

    python scripts/ibm_aml_attacks.py prepare --name HI-Small --attack reorder
    python scripts/ibm_aml_attacks.py models  --name HI-Small --seed 0
    python scripts/ibm_aml_attacks.py table   --name HI-Small

Outputs: data/ibm_aml_proc/<name>_attack_<attack>.pkl (attacked test snapshot) and
results/<name>/attack_seed<s>.json, attack_summary.json.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ibm_aml_common as C  # noqa: E402
from ibm_aml_combine import feats  # noqa: E402
from ibm_aml_confirm import load as load_clean  # noqa: E402
from ibm_aml_models import GNN  # noqa: E402
from ibm_aml_temporal_cycles import TemporalCycleMonitor  # noqa: E402

ATTACKS = ["reorder", "lengthen", "camouflage", "combined"]
CAP, W, TAU = 12, 168, 72.0
N_COVER = 5                      # cover transfers out and in, per attacked account
MODELS = [("Graph Transformer", "matched block"), ("Graph Transformer", "ranked block + temporal cycles")]
MONITORS = {"Closed-walk monitor, L<=12": lambda s, tc: C.monitor_from_diag(s["diag_bin12"][s["nodes"]], 2),
            "Temporal-cycle monitor, W=168h": lambda s, tc: np.log1p(tc[s["nodes"]])}
PROC = os.path.join(C.ROOT, "data", "ibm_aml_proc")


# ------------------------------------------------------------------ attacks
def _tx_of_patterns(z, sel):
    """Main-ledger index of each selected pattern record (matched on src, dst, minute, laundering)."""
    lau = np.where(z["y"] == 1)[0]
    pool = {}
    for i in lau:
        pool.setdefault((int(z["src"][i]), int(z["dst"][i]), int(z["t"][i])), []).append(int(i))
    out = []
    for j in sel:
        k = (int(z["p_src"][j]), int(z["p_dst"][j]), int(z["p_t"][j]))
        out.append(pool[k].pop(0))
    return np.array(out, np.int64)


def attack(z, name):
    """Return a modified copy of the ledger z and a description of what was changed."""
    rng = np.random.default_rng(12345)
    T1, T2 = C.cuts(z)
    Tend = int(z["t"][-1])
    z = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in z.items()}
    cyc = np.where(z["p_type"] == 0)[0]
    att = sorted({int(a) for a in z["p_attempt"][cyc] if (z["p_t"][(z["p_attempt"] == a)] >= T2).any()})
    info = {"attempts_attacked": len(att), "tx_reordered": 0, "mules_added": 0, "tx_added": 0, "cover_tx": 0}
    steps = ATTACKS[:3] if name == "combined" else [name]
    new = {k: [] for k in ("src", "dst", "t", "usd", "fmt", "cur", "xcur", "y", "order")}
    newp = {k: [] for k in ("p_src", "p_dst", "p_t", "p_type", "p_attempt")}
    N = len(z["accounts"]); new_acc = []
    accounts_hit = set()
    for a in att:
        recs = np.where((z["p_attempt"] == a))[0]
        recs = recs[np.argsort(z["p_t"][recs], kind="stable")]
        k_all = len(recs)
        test_recs = recs[z["p_t"][recs] >= T2]
        tx = _tx_of_patterns(z, test_recs)
        accounts_hit.update(z["src"][tx].tolist()); accounts_hit.update(z["dst"][tx].tolist())
        if "reorder" in steps and len(tx) > 1:
            tt = z["t"][tx].copy()
            z["t"][tx] = tt[::-1]; z["p_t"][test_recs] = tt[::-1]
            info["tx_reordered"] += len(tx)
        if "lengthen" in steps:
            k_pre = k_all - len(tx)
            m = max(1, math.ceil((CAP + 1 - k_pre) / len(tx)) - 1)
            for i, r in zip(tx, test_recs):
                u, v = int(z["src"][i]), int(z["dst"][i])
                chain = list(range(N, N + m)); N += m
                new_acc += [f"ATTACK_MULE_{a}_{len(new_acc) + q}" for q in range(m)]
                info["mules_added"] += m
                hops = [u] + chain + [v]
                # the original hop becomes the first link u -> m1; the rest are added at the same minute
                z["dst"][i] = hops[1]; z["p_dst"][r] = hops[1]
                for q in range(1, len(hops) - 1):
                    for key in ("usd", "fmt", "cur", "xcur", "y", "t"):
                        new[key].append(z[key][i])
                    new["src"].append(hops[q]); new["dst"].append(hops[q + 1]); new["order"].append(i + q / (m + 1.0))
                    newp["p_src"].append(hops[q]); newp["p_dst"].append(hops[q + 1]); newp["p_t"].append(z["t"][i])
                    newp["p_type"].append(0); newp["p_attempt"].append(a)
                    info["tx_added"] += 1
    if "camouflage" in steps:
        test = np.where(z["t"] >= T2)[0]
        active = np.unique(np.concatenate([z["src"][test], z["dst"][test]]))
        for acc in sorted(accounts_hit):
            for direction in (0, 1):
                for _ in range(N_COVER):
                    j = int(rng.choice(test))                      # draw amount, format, currency from the window
                    other = int(rng.choice(active))
                    s_, d_ = (acc, other) if direction == 0 else (other, acc)
                    if s_ == d_:
                        continue
                    new["src"].append(s_); new["dst"].append(d_)
                    new["t"].append(int(rng.integers(T2, Tend + 1)))
                    for key in ("usd", "fmt", "cur", "xcur"):
                        new[key].append(z[key][j])
                    new["y"].append(0); new["order"].append(len(z["t"]) + len(new["order"]))
                    info["cover_tx"] += 1
    if new["src"]:
        order = np.concatenate([np.arange(len(z["t"]), dtype=float), np.array(new["order"], float)])
        for key in ("src", "dst", "t", "usd", "fmt", "cur", "xcur", "y"):
            z[key] = np.concatenate([z[key], np.array(new[key], dtype=z[key].dtype)])
        ix = np.lexsort((order, z["t"]))                          # by minute, then original position
        for key in ("src", "dst", "t", "usd", "fmt", "cur", "xcur", "y"):
            z[key] = z[key][ix]
    else:
        ix = np.argsort(z["t"], kind="stable")
        for key in ("src", "dst", "t", "usd", "fmt", "cur", "xcur", "y"):
            z[key] = z[key][ix]
    for key in newp:
        if newp[key]:
            z[key] = np.concatenate([z[key], np.array(newp[key], dtype=z[key].dtype)])
    if new_acc:
        z["accounts"] = np.concatenate([z["accounts"], np.array(new_acc, dtype=z["accounts"].dtype)])
    assert int(z["t"][-1]) <= Tend and (np.diff(z["t"]) >= 0).all()
    info["accounts_attacked"] = len(accounts_hit)
    return z, (T1, T2, Tend), info


def prepare(a):
    z = C.load(a.name)
    z_att, (T1, T2, Tend), info = attack(z, a.attack)
    assert C.cuts(z) == [T1, T2]                                 # cuts are those of the clean ledger
    t0 = time.time()
    s = C.snapshot(z_att, T2, Tend, (TAU,), end=True)
    from tgrad.simulation.monitor import StreamingCycleMonitor
    N = len(z_att["accounts"])
    sm = StreamingCycleMonitor(N, tau_h=TAU)
    th = z_att["t"] / 60.0
    for i in range(len(th)):
        sm.on_commit(NS(id=i, src=int(z_att["src"][i]), dst=int(z_att["dst"][i]), finish=float(th[i])))
    s["stream"] = sm.node_scores_at(Tend / 60.0)
    mon = TemporalCycleMonitor(N, W)
    src, dst = z_att["src"].tolist(), z_att["dst"].tolist()
    for i in range(len(th)):
        mon.on_commit(src[i], dst[i], th[i])
    tc = mon.counts[CAP].astype(float)
    info.update(build_sec=time.time() - t0, n_tx=int(len(th)), n_accounts=N,
                test_accounts=int(len(s["nodes"])), test_illicit=int(s["y"].sum()),
                test_cycle=int((s["pmask"][:, 0] & (s["y"] == 1)).sum()))
    pickle.dump({"test": s, "tc": tc, "info": info},
                open(os.path.join(PROC, f"{a.name}_attack_{a.attack}.pkl"), "wb"), protocol=4)
    print(a.name, a.attack, json.dumps(info), flush=True)


# ------------------------------------------------------------------ models
def models(a):
    torch.set_num_threads(a.threads)
    tau, S, tc = load_clean(a.name)
    assert tau == TAU
    AT = {}
    for atk in ATTACKS:
        d = pickle.load(open(os.path.join(PROC, f"{a.name}_attack_{atk}.pkl"), "rb"))
        AT[atk] = (d["test"], d["tc"], d["info"])
    tr = S["train"]; ytr = tr["y"]
    pw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    out_path = os.path.join(C.ROOT, "results", a.name, f"attack_seed{a.seed}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res["_meta"] = {"seed": a.seed, "epochs": a.epochs, "attacks": {k: v[2] for k, v in AT.items()}}
    combine = json.load(open(os.path.join(C.ROOT, "results", a.name, f"combine_seed{a.seed}.json")))

    N0 = S["test"]["attr"].shape[0]                    # accounts of the clean ledger; attack mules come after
    sc_path = os.path.join(C.ROOT, "results", a.name, f"attack_scores_seed{a.seed}.npz")
    saved = dict(np.load(sc_path)) if os.path.exists(sc_path) else {}

    def ev(sc_tr, s, sc):
        thr1, thr2 = C.best_f1_threshold(ytr, sc_tr), C.fpr_threshold(ytr, sc_tr)
        r = C.evaluate(s["y"], sc, s["pmask"], thr1, thr2)
        # the CYCLE accounts of the clean ledger only, so new attack mules cannot inflate recall
        sc = np.asarray(sc, float); y = s["y"]
        orig = (s["pmask"][:, 0]) & (y == 1) & (s["nodes"] < N0)
        lic = y == 0
        sel = orig | lic
        from sklearn.metrics import roc_auc_score
        r["by_pattern"]["CYCLE_original"] = {"n": int(orig.sum()), "Recall@1%FPR": float((sc[orig] > thr2).mean()),
                                             "AUC_vs_licit": float(roc_auc_score(orig[sel], sc[sel]))}
        return r

    for nm, f in MONITORS.items():
        if nm in res:
            continue
        st = f(tr, tc["train"])
        res[nm] = {"clean": ev(st, S["test"], f(S["test"], tc["test"]))}
        for atk, (s, tca, _) in AT.items():
            res[nm][atk] = ev(st, s, f(s, tca))
    trn = torch.tensor(tr["nodes"]); yt = torch.tensor(ytr)
    for kind, fs in MODELS:
        name = f"{kind} + {fs}"
        if name in res:
            continue
        F = {k: feats(S[k], tau, tc[k], fs) for k in ("train", "test")}
        mu = F["train"][tr["nodes"]].mean(0); sd = F["train"][tr["nodes"]].std(0) + 1e-8
        X = {k: torch.tensor((F[k] - mu) / sd, dtype=torch.float32) for k in F}
        for atk, (s, tca, _) in AT.items():
            X[atk] = torch.tensor((feats(s, tau, tca, fs) - mu) / sd, dtype=torch.float32)
        del F
        EI = {"train": torch.tensor(tr["ei"]), "test": torch.tensor(S["test"]["ei"])}
        EI.update({atk: torch.tensor(v[0]["ei"]) for atk, v in AT.items()})
        torch.manual_seed(a.seed); t0 = time.time()
        net = GNN(kind, X["train"].shape[1]); o = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=5e-4)
        cw = torch.tensor([1.0, pw])
        for _ in range(a.epochs):
            net.train(); o.zero_grad()
            nn.functional.cross_entropy(net(X["train"], EI["train"])[trn], yt, weight=cw).backward(); o.step()
        net.eval()
        with torch.no_grad():
            p = lambda k, nodes: torch.softmax(net(X[k], EI[k]), 1)[:, 1].numpy()[nodes]
            sc_tr = p("train", tr["nodes"])
            sc_c = p("test", S["test"]["nodes"])
            res[name] = {"clean": ev(sc_tr, S["test"], sc_c)}
            saved[f"{name}|train"] = sc_tr; saved[f"{name}|clean"] = sc_c
            for atk, (s, _, _) in AT.items():
                sc_a = p(atk, s["nodes"])
                res[name][atk] = ev(sc_tr, s, sc_a)
                saved[f"{name}|{atk}"] = sc_a
            np.savez_compressed(sc_path, **saved)
        res[name]["train_sec"] = time.time() - t0
        # the clean run must reproduce the development run of the same model and seed
        ref = combine[name]["test"]["ROC-AUC"]
        res[name]["clean_matches_combine"] = abs(res[name]["clean"]["ROC-AUC"] - ref) < 1e-6
        line = " ".join(f"{k}: AUC={res[name][k]['ROC-AUC']:.3f} PR={res[name][k]['PR-AUC']:.4f} "
                        f"CYC={res[name][k]['by_pattern']['CYCLE']['Recall@1%FPR']:.3f}" for k in ["clean"] + ATTACKS)
        print(f"[seed {a.seed}] {name} | {line} | matches combine: {res[name]['clean_matches_combine']}", flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
    json.dump(res, open(out_path, "w"), indent=1)


def table(a):
    base = os.path.join(C.ROOT, "results", a.name)
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(base, "attack_seed[0-9].json")))]
    keys = {"ROC-AUC": lambda e: e["ROC-AUC"], "PR-AUC": lambda e: e["PR-AUC"], "R@1%FPR": lambda e: e["Recall@1%FPR"],
            "CYCLE R@1%FPR": lambda e: e["by_pattern"]["CYCLE"]["Recall@1%FPR"],
            "CYCLE AUC": lambda e: e["by_pattern"]["CYCLE"]["AUC_vs_licit"],
            "orig CYCLE R@1%FPR": lambda e: e["by_pattern"]["CYCLE_original"]["Recall@1%FPR"],
            "orig CYCLE AUC": lambda e: e["by_pattern"]["CYCLE_original"]["AUC_vs_licit"]}
    names = list(MONITORS) + [f"{k} + {f}" for k, f in MODELS]
    out = {"attacks": runs[0]["_meta"]["attacks"], "n_seeds": len(runs), "rows": {}}
    for nm in names:
        out["rows"][nm] = {}
        for cond in ["clean"] + ATTACKS:
            vals = {k: [f(r[nm][cond]) for r in runs if nm in r] for k, f in keys.items()}
            out["rows"][nm][cond] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in vals.items() if v}
        out["rows"][nm]["clean_matches_combine"] = all(r[nm].get("clean_matches_combine", True) for r in runs if nm in r)
    json.dump(out, open(os.path.join(base, "attack_summary.json"), "w"), indent=1)
    for nm, d in out["rows"].items():
        print(nm)
        for cond in ["clean"] + ATTACKS:
            e = d[cond]
            print(f"   {cond:<10} " + "  ".join(f"{k} {e[k][0]:.3f}±{e[k][1]:.3f}" for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "models", "table"])
    ap.add_argument("--name", default="HI-Small")
    ap.add_argument("--attack", choices=ATTACKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    {"prepare": prepare, "models": models, "table": table}[a.mode](a)


if __name__ == "__main__":
    main()
