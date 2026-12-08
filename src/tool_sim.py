"""Blocco C: simulazione dell'azione per lo strumento (Monte Carlo sul modello di decisione).

Che cosa fa
-----------
Data una situazione (l'uscita di decide() in tool_model.py: secondo tau, cluster, R,
probabilita' dei 5 esiti), gioca l'azione molte volte (2.000) in due versioni:

  "se tira adesso"  si estrae l'esito del tiro con le probabilita' del modello del tiro:
                    canestro (v punti), canestro + fallo (v + un libero), fallo (v liberi),
                    errore con rimbalzo offensivo (nuova azione: V_oreb in media), errore con
                    rimbalzo difensivo (0). I liberi si estraggono con la percentuale FT.
  "se aspetta"      un secondo alla volta, con gli stessi ingredienti di Bellman (fase 3):
                    1. dalla cella (tau, c) si estrae dove si e' un secondo dopo con le
                       transizioni P_tau(. | c) (P_k12_p0.05.npy): un cluster a tau-1, palla
                       persa (0 punti) o fallo personale (V_pf(tau-1) punti, in media);
                    2. nella nuova cella si estrae UNO STATO VERO della stagione (dagli stati
                       di decisione della catena, mdp_states_k12.csv), con il suo R fuori
                       campione e le sue probabilita' degli esiti; R vale solo dove il tiro
                       e' disponibile e ammesso dal vincolo (propensione >= 5% o tiro vero),
                       come in solve_mdp.py --min-prop 0.05;
                    3. se R >= C_tau(c) si tira (esito estratto come sopra), altrimenti si
                       continua; a 0 secondi senza tiro l'azione finisce con 0 punti.

Perche' e' un controllo: la media dei punti "se aspetta" deve tornare C (valore di
aspettare calcolato da Bellman) e quella "se tira" deve tornare R, a meno dell'errore
Monte Carlo (con 2.000 azioni circa +-0,03). "python src/tool_sim.py build" lo verifica su
celle prese a caso.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/tool_sim.py build > results/tool/sim_build.txt
Scrive results/tool/sim_cells.joblib (gli stati veri raggruppati per cella: R, probabilita',
valore del tiro): lo usa l'app (pulsante "Simulate the possession").
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import tool_model as tm

SIM = tm.OUT / "sim_cells.joblib"
N_SIM = 2000
# esiti finali della simulazione (per il conteggio e i racconti)
ENDS = ["made", "and_one", "fouled", "missed_oreb", "missed_dreb", "turnover", "personal_foul", "clock_out"]
END_EN = {"made": "made shot", "and_one": "made shot + foul", "fouled": "fouled, free throws",
          "missed_oreb": "missed, offensive rebound", "missed_dreb": "missed, defensive rebound",
          "turnover": "turnover", "personal_foul": "non-shooting foul",
          "clock_out": "shot clock ran out without a shot"}
# gli esiti del modello del tiro sono in un altro ordine (tm.CLASSES): da indice di classe a indice in ENDS
CLS2END = np.array([ENDS.index(c) for c in tm.CLASSES])
# perche' in un momento vero non si puo' tirare (per i racconti dell'app)
NO_SHOT = {0: None, 1: "no_ball", 2: "back_court", 3: "too_far", 4: "unusual", 5: None}
NO_SHOT_EN = {"no_ball": "nobody holds the ball", "back_court": "ball in the back court",
              "too_far": "too far from the basket", "unusual": "unusual shot"}


# --------------------------------------------------------------------------- build
def build_sim(min_prop=tm.MIN_PROP):
    """Stati veri per cella: R ammesso (NaN se il tiro non e' disponibile o non ammesso),
    probabilita' dei 5 esiti e valore del tiro (2 o 3)."""
    P3, DATA, K = tm.P3, tm.DATA, tm.K
    mdp = pd.read_csv(P3 / f"mdp_states_k{K}.csv",
                      usecols=["chance_id", "t_to_end", "tau", "cluster", "R_rf", "shot_available", "shot_taken"])
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", "p_shot_rf"])
    pcols = [f"p_{c}_rf" for c in tm.CLASSES]
    sc = pd.read_csv(DATA / "states_scored.csv", usecols=["chance_id", "t_to_end", "v_hyp"] + pcols)
    st = pd.read_csv(DATA / "states.csv", usecols=["chance_id", "t_to_end", "has_ball", "frontcourt", "dist_basket"])
    d = mdp.merge(pr, on=["chance_id", "t_to_end"], how="left").merge(
        sc, on=["chance_id", "t_to_end"], how="left").merge(st, on=["chance_id", "t_to_end"], how="left")
    prop = d["p_shot_rf"].fillna(0.0)
    allowed = (d["shot_available"] == 1) & ((prop >= min_prop) | (d["shot_taken"] == 1))
    R = d["R_rf"].where(allowed).to_numpy(float).copy()
    p = d[pcols].to_numpy(float)
    ok = allowed.to_numpy() & np.isfinite(p).all(axis=1)
    R[~ok] = np.nan                       # senza probabilita' non si puo' estrarre l'esito
    p = np.where(np.isfinite(p), p, 0.0)
    # motivo per cui non si tira: 1 nessuno ha la palla, 2 meta' campo difensiva, 3 troppo
    # lontano, 4 propensione sotto il minimo (tiro inusuale), 5 altro (probabilita' mancanti)
    why = np.zeros(len(d), np.int8)
    avail = d["shot_available"].to_numpy() == 1
    why[~avail & (d["has_ball"].to_numpy() != 1)] = 1
    why[~avail & (why == 0) & (d["frontcourt"].to_numpy() != 1)] = 2
    why[~avail & (why == 0)] = 3
    why[avail & ~allowed.to_numpy()] = 4
    why[allowed.to_numpy() & ~ok] = 5
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-9, None)
    order = np.lexsort((d["cluster"].to_numpy(), d["tau"].to_numpy()))
    tau, cl = d["tau"].to_numpy()[order], d["cluster"].to_numpy()[order]
    start = np.zeros((tm.T + 1, K), int)
    count = np.zeros((tm.T + 1, K), int)
    keys = tau * K + cl
    uniq, first, cnt = np.unique(keys, return_index=True, return_counts=True)
    start[uniq // K, uniq % K], count[uniq // K, uniq % K] = first, cnt
    sim = dict(R=R[order].astype(np.float32), p=p[order].astype(np.float32),
               v=d["v_hyp"].fillna(2).to_numpy()[order].astype(np.int8),
               why=why[order], prop=prop.to_numpy()[order].astype(np.float32),
               start=start, count=count, min_prop=min_prop, n_states=int(len(d)),
               share_allowed=float(np.isfinite(R).mean()))
    return sim


def load_sim(path=SIM):
    return joblib.load(path) if Path(path).exists() else None


# ------------------------------------------------------------------------ simulate
def _shot_outcome(rng, p, v, ft, v_oreb):
    """Esiti e punti di tiri con probabilita' p (n x 5) e valore v (n)."""
    u = rng.random(len(p))[:, None]
    k = (u > np.cumsum(p, axis=1)).sum(axis=1).clip(max=4)
    pts = np.zeros(len(p))
    pts[k == 2] = v[k == 2]
    a1 = k == 3
    pts[a1] = v[a1] + (rng.random(a1.sum()) < ft)
    fo = k == 4
    pts[fo] = rng.binomial(v[fo], ft)
    pts[k == 1] = v_oreb
    return CLS2END[k], pts                # indice in ENDS (non in tm.CLASSES)


def simulate_wait(tau0, c0, b, sim, n=N_SIM, seed=0, n_stories=3):
    """n azioni che ASPETTANO dalla cella (tau0, c0) e poi seguono la politica ottima."""
    rng = np.random.default_rng(seed)
    P, C, ft, vo, vpf = b["P"], b["C"], b["ft"], b["v_oreb"], b["v_pf"]
    K = C.shape[1]
    tau = np.full(n, int(tau0))
    cl = np.full(n, int(c0))
    alive = np.ones(n, bool)
    pts = np.zeros(n)
    end = np.full(n, -1)
    t_end = np.zeros(n)
    story = [[] for _ in range(min(n_stories, n))]
    if tau0 <= 0:                         # a 0 secondi aspettare vuol dire perdere il tiro
        end[:] = ENDS.index("clock_out")
        return _summary(pts, end, t_end, story, tau0)
    while alive.any():
        idx = np.flatnonzero(alive)
        # 1. transizione da (tau, c): cluster a tau-1, palla persa o fallo personale
        dest = np.empty(len(idx), int)
        for (t, c) in set(zip(tau[idx], cl[idx])):
            m = (tau[idx] == t) & (cl[idx] == c)
            row = P[t, c] / P[t, c].sum()
            dest[m] = rng.choice(len(row), size=m.sum(), p=row)
        t_now = tau[idx] - 1
        to = dest == K + 0
        pf = dest == K + 1
        for mask, name in ((to, "turnover"), (pf, "personal_foul")):
            j = idx[mask]
            end[j] = ENDS.index(name)
            pts[j] = 0.0 if name == "turnover" else vpf[np.maximum(t_now[mask], 0)]
            t_end[j] = tau0 - t_now[mask]
            alive[j] = False
        go = ~(to | pf)
        j = idx[go]
        tau[j], cl[j] = t_now[go], dest[go]
        # 2. uno stato vero della nuova cella
        cnt = sim["count"][tau[j], cl[j]]
        has = cnt > 0
        pick = np.where(has, sim["start"][tau[j], cl[j]] + (rng.random(len(j)) * np.maximum(cnt, 1)).astype(int), 0)
        R = np.where(has, sim["R"][pick], np.nan)
        thr = C[tau[j], cl[j]]
        shoot = np.isfinite(R) & (R >= thr)
        # 3. tiro: esito estratto
        if shoot.any():
            js = j[shoot]
            k, sp = _shot_outcome(rng, sim["p"][pick[shoot]].astype(float), sim["v"][pick[shoot]].astype(int), ft, vo)
            pts[js], end[js] = sp, k
            t_end[js] = tau0 - tau[js]
            alive[js] = False
        out = (~shoot) & (tau[j] <= 0)
        if out.any():
            jo = j[out]
            end[jo] = ENDS.index("clock_out")
            t_end[jo] = tau0
            alive[jo] = False
        for s in range(len(story)):       # racconti: le prime azioni simulate
            w = np.flatnonzero(idx == s)
            if not len(w):
                continue
            w = w[0]
            if to[w] or pf[w]:
                story[s].append(dict(tau=int(t_now[w]), event=ENDS[end[s]], points=round(float(pts[s]), 2)))
                continue
            g = np.flatnonzero(j == s)[0]
            step = dict(tau=int(tau[s]), cluster=int(cl[s]),
                        R=None if not np.isfinite(R[g]) else round(float(R[g]), 2), C=round(float(thr[g]), 2),
                        shoot=bool(shoot[g]))
            if step["R"] is None:          # perche' non si tira (file di build vecchi: senza motivo)
                if not has[g]:
                    step["why"] = "no_ball"
                elif "why" in sim:
                    step["why"] = NO_SHOT.get(int(sim["why"][pick[g]]))
                    if step["why"] == "unusual":
                        step["prop"] = round(float(sim["prop"][pick[g]]), 3)
            if not alive[s]:
                step.update(event=ENDS[end[s]], points=round(float(pts[s]), 2))
            story[s].append(step)
    return _summary(pts, end, t_end, story, tau0)


def simulate_shoot(o, b, n=N_SIM, seed=1):
    """n tiri subito, con le probabilita' di decide()."""
    rng = np.random.default_rng(seed)
    p = np.array([o["p"][c] for c in tm.CLASSES], float)
    k, pts = _shot_outcome(rng, np.tile(p, (n, 1)), np.full(n, int(o["value"])), b["ft"], b["v_oreb"])
    return _summary(pts, k, np.zeros(n), [], o["tau"])


def _summary(pts, end, t_end, story, tau0):
    n = len(pts)
    shares = {e: float(np.mean(end == i)) for i, e in enumerate(ENDS)}
    shot = np.isin(end, CLS2END)
    return dict(n=n, mean=float(pts.mean()), se=float(pts.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                ends=shares, share_shot=float(shot.mean()),
                mean_wait=float(t_end[shot].mean()) if shot.any() else None, stories=story)


def simulate(o, b, sim, n=N_SIM, seed=0):
    """Le due versioni per l'uscita di decide(): {"shoot": ... o None, "wait": ...}."""
    out = dict(shoot=None, wait=None, R=o.get("R"), C=o["C"])
    if o.get("available") and o.get("p"):
        out["shoot"] = simulate_shoot(o, b, n, seed + 1)
    out["wait"] = simulate_wait(o["tau"], o["cluster"], b, sim, n, seed)
    return out


# --------------------------------------------------------------------------- main
def check(b, sim, n_cells=40, n=4000, seed=0):
    """La media "se aspetta" deve tornare C, cella per cella."""
    rng = np.random.default_rng(seed)
    cells = [(t, c) for t in range(1, tm.T + 1) for c in range(b["C"].shape[1]) if sim["count"][t, c] > 0]
    pick = [cells[i] for i in rng.choice(len(cells), size=min(n_cells, len(cells)), replace=False)]
    diffs, z = [], []
    print(f"{'tau':>4} {'cluster':>7} {'C (Bellman)':>12} {'simulato':>9} {'+-1,96 es':>10}")
    for t, c in sorted(pick):
        s = simulate_wait(t, c, b, sim, n=n, seed=seed + t * 100 + c)
        diffs.append(s["mean"] - b["C"][t, c])
        z.append(diffs[-1] / max(s["se"], 1e-9))
        print(f"{t:>4} {c:>7} {b['C'][t, c]:>12.3f} {s['mean']:>9.3f} {1.96 * s['se']:>10.3f}")
    z = np.array(z)
    print(f"\nDifferenza media simulato - C: {np.mean(diffs):+.4f}; celle fuori dall'intervallo al 95%: "
          f"{np.mean(np.abs(z) > 1.96):.0%} (attese circa 5%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    args = ap.parse_args()
    b = tm.load_bundle()
    if args.cmd == "build":
        sim = build_sim()
        joblib.dump(sim, SIM, compress=3)
        print(f"Stati veri per la simulazione: {sim['n_states']:,}; con tiro ammesso (vincolo "
              f"{sim['min_prop']:.0%}): {sim['share_allowed']:.1%}")
        print(f"Celle con stati: {(sim['count'] > 0).sum()} su {sim['count'].size}")
        print(f"Scritto {SIM} ({SIM.stat().st_size / 2**20:.1f} MB)\n")
    sim = load_sim()
    if "why" in sim:
        w = pd.Series(sim["why"]).map({0: "tiro ammesso", 1: "nessuno ha la palla", 2: "meta' campo difensiva",
                                       3: "troppo lontano", 4: "tiro inusuale (propensione < 5%)", 5: "altro"})
        print("Momenti veri per motivo:\n" + w.value_counts(normalize=True).round(3).to_string() + "\n")
    print("=== Controllo: \"se aspetta\" simulato contro C di Bellman, celle a caso ===")
    check(b, sim)


if __name__ == "__main__":
    main()
