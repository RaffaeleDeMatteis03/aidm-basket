"""Blocco C: le decisioni al limite ("borderline decisions") e il fallo cercato.

Perche' serve
-------------
Il consiglio del modello e' "tira se R >= C". Quando R e C sono vicini il consiglio dipende da
dettagli: rifare la foresta con un altro seme casuale sposta R di circa +-0,05 (controllo dei
falli, blocco B). Questo script misura quanto conta: quante decisioni stanno vicino alla soglia
e dove, quanto valgono, se i punti reali le distinguono, e un caso particolare di cui si e'
parlato nel gruppo: il giocatore che tira con il difensore addosso aspettandosi il fallo.

Tutto con gli stessi ingredienti di E6 (real_outcomes.py): R fuori campione per partita (fase 2),
soglie C calcolate sulle ALTRE partite (5 gruppi, cross_fit), vincolo di propensione del 5%,
punti reali Y(s) = punti dell'azione da s in poi (rimbalzo offensivo = V_oreb, fallo personale =
V_pf). Non si usa lo strumento (tool_model.py): li' R e' "nel campione".
Margine di uno stato: m = R - C_opt. Decisione "al limite": |m| < 0,05 (la banda dello strumento).

Parti
-----
1. Quante e dove: quota di stati con tiro ammesso entro +-0,025 / 0,05 / 0,10 dalla soglia, per
   fascia di secondi e per cluster; quante azioni ne contengono almeno una.
2. Quanto costano. Lemma della differenza di prestazione (performance difference lemma):
   V_ott(s0) - V_oss(s0) = somma, lungo le azioni giocate, di V_ott(s) - Q_ott(s, scelta fatta).
   In uno stato dove il giocatore fa il contrario del consiglio questa differenza vale |R - C_ott|
   (se aspetta quando R > C perde R - C; se tira quando R < C perde C - R); altrove vale 0.
   Sommando |m| sugli stati in cui il giocatore si e' discostato e dividendo per il numero di
   azioni si ottiene il vantaggio della politica ottima sui giocatori (E5: 0,125 per possesso,
   limite superiore) e lo si divide per fasce di |m|: quanta parte sta nelle decisioni al limite.
   Per la soglia fissa (non giocata davvero) si contano solo gli stati di disaccordo.
3. Punti reali: la differenza delle differenze di E6 (strati A: fascia di secondi x quinto di
   propensione) calcolata separatamente dentro e fuori dalla banda.
4. Placebo: R ricalcolato con un altro seme della foresta (stessi dati, stessi gruppi di partite);
   con le stesse soglie, quanti consigli cambiano e quanti di questi stavano nella banda.
5. Il fallo cercato: per distanza del difensore piu' vicino, quanto tirano i giocatori, quanta
   parte di R viene dai liberi, cosa consiglia il modello, punti reali. Due prove:
   a) a parita' di R (decile) e di secondi, i giocatori tirano di piu' quando il fallo e' piu'
      probabile (terzo piu' alto contro terzo piu' basso della probabilita' di fallo)?
   b) sui tiri veri, la probabilita' di fallo prevista si realizza (calibrazione per quinti)?
6. Esempi concreti (giocatore, secondi, R, C, esito vero) per il report e le slide.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/borderline.py > results/blockC/borderline.txt
Opzioni: --band 0.05, --n-boot 1000, --no-placebo (salta la parte 4: e' quella lenta, alcuni
minuti), --fixed 1.08 (soglia fissa migliore di E5), --k 12, --min-prop 0.05, --alpha 20.
Scrive in results/blockC: borderline_bands.csv, borderline_by_tau.csv, borderline_by_cluster.csv,
borderline_regret.csv, borderline_did.csv, borderline_foul.csv, borderline_foul_calib.csv e la
figura fig_borderline.png (copiata anche in report/).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from real_outcomes import (BAND_LABELS, BANDS, cross_fit, did_tensor, did_with_ci, fmt_ci,
                           section)
from solve_mdp import SEED, absorb_table, apply_min_prop, realized_value

import matplotlib  # noqa: E402  (real_outcomes ha gia' scelto il backend Agg)
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path("data/processed")
P3 = Path("results/phase3")
OUT = Path("results/blockC")
REPORT = Path("report")
CLOSE = 2.0                          # ft: "difensore addosso" (come foul_check.py)
DEF_BANDS = [0, 2, 4, 6, 10, np.inf]
DEF_LABELS = ["0-2", "2-4", "4-6", "6-10", "10+"]
ABS_BINS = [0, 0.025, 0.05, 0.10, 0.20, np.inf]
ABS_LABELS = ["<0,025", "0,025-0,05", "0,05-0,10", "0,10-0,20", ">=0,20"]
# descrizioni dei 12 cluster (k-means k = 12, configurazione "D"; come in tool_app.py)
CLUSTER_LABELS = {
    5: "vicino al canestro (~5 ft)", 7: "dentro l'arco, difesa chiusa (~13 ft)",
    6: "palla libera/in volo vicino al canestro", 11: "attorno alla linea da 3 (un lato)",
    2: "attorno alla linea da 3 (altro lato)", 8: "portatore che imposta (~35 ft)",
    9: "palla in volo, passaggi sul perimetro", 0: "transizione a meta' campo",
    1: "meta' campo difensiva", 10: "meta' campo difensiva, compagni avanti",
    3: "meta' campo difensiva (in fondo)", 4: "meta' campo difensiva (difesa lontana)",
}
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa3b2"


def boot_share(num, den, games, n_boot, rng):
    """Intervallo bootstrap (partite) di sum(num) / sum(den)."""
    d = pd.DataFrame({"n": num, "d": den, "g": games}).groupby("g")[["n", "d"]].sum()
    N, D = d["n"].to_numpy(), d["d"].to_numpy()
    G = len(d)
    b = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        b.append((w @ N) / max(w @ D, 1e-12))
    return np.percentile(b, [2.5, 97.5])


def strat_diff(y, group, stratum, games, n_boot, rng):
    """Differenza pesata (gruppo 1 - gruppo 0) dentro gli strati, con IC bootstrap per partite.
    Peso dello strato n1*n0/(n1+n0), come la DdD di E6."""
    d = pd.DataFrame({"y": y, "g": group.astype(int), "s": stratum, "game": games})
    codes = d["game"].astype("category").cat.codes.to_numpy().astype(np.int64)   # int8 trabocca
    G, S = int(codes.max()) + 1, int(d["s"].max()) + 1
    key = (codes * S + d["s"].to_numpy().astype(np.int64)) * 2 + d["g"].to_numpy().astype(np.int64)
    n = np.bincount(key, minlength=G * S * 2).reshape(G, S, 2).astype(float)
    sm = np.bincount(key, weights=d["y"].to_numpy(float), minlength=G * S * 2).reshape(G, S, 2)

    def stat(w):
        N, Sm = np.tensordot(w, n, 1), np.tensordot(w, sm, 1)
        ok = (N[:, 0] > 0) & (N[:, 1] > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = Sm[:, 1] / N[:, 1] - Sm[:, 0] / N[:, 0]
            wt = N[:, 1] * N[:, 0] / (N[:, 1] + N[:, 0])
        wt, diff = np.where(ok, wt, 0), np.where(ok, diff, 0)
        return (wt * diff).sum() / max(wt.sum(), 1e-12)

    point = stat(np.ones(G))
    boots = [stat(np.bincount(rng.integers(0, G, G), minlength=G).astype(float)) for _ in range(n_boot)]
    return point, *np.percentile(boots, [2.5, 97.5])


def ft_from_chances():
    """Percentuale ai liberi come estimate_ft_pct (shot_model.py), da chances.csv: liberi segnati /
    tentati sui falli su tiro e sugli and-one, senza i tiri con posizione incompatibile."""
    c = pd.read_csv(DATA / "chances.csv", usecols=["outcome", "foul_type", "and_one", "points", "shot_value",
                                                   "ft_attempts", "pos_incompatible"])
    c = c[c["pos_incompatible"] != 1]
    sf = c[(c["outcome"] == "foul") & (c["foul_type"] == "shooting")]
    a1 = c[(c["outcome"] == "shot_made") & (c["and_one"] == 1)]
    made = sf["points"].sum() + (a1["points"] - a1["shot_value"]).sum()
    return made / (sf["ft_attempts"].sum() + a1["ft_attempts"].sum())


def placebo_R(a, seed):
    """R degli stati di a con una foresta identica ma un altro seme (fuori campione per partita)."""
    from sklearn.model_selection import GroupKFold
    from score_states import prepare_states
    from shot_model import (CLASSES, N_FOLDS, PLAYER_BLOCKS, clean_features, estimate_ft_pct,
                            expected_points, load_shots, load_states, load_v_oreb, make_forest,
                            model_features, normalize)
    feats = model_features(PLAYER_BLOCKS)
    report = []
    shots = clean_features(load_shots(), report)
    ft, _, _ = estimate_ft_pct(shots)
    v_oreb = load_v_oreb()
    X = prepare_states(load_states(), shots["handler_speed"].median())
    if PLAYER_BLOCKS:
        from player_features import add_player_features
        shots = add_player_features(shots)
        X = add_player_features(X)
    X = X.merge(a[["chance_id", "t_to_end"]], on=["chance_id", "t_to_end"], how="inner").reset_index(drop=True)
    games = np.array(sorted(X["game_id"].unique()))
    P = np.full((len(X), len(CLASSES)), np.nan)
    for k, (_, test_idx) in enumerate(GroupKFold(n_splits=N_FOLDS).split(games, groups=games)):
        test_games = set(games[test_idx])
        tr = shots[~shots["game_id"].isin(test_games)]
        te = X["game_id"].isin(test_games).to_numpy()
        m = make_forest()
        m.set_params(random_state=seed)
        m.fit(tr[feats], tr["y"].to_numpy())
        p = np.zeros((te.sum(), len(CLASSES)))
        p[:, m.classes_] = m.predict_proba(X.loc[te, feats])
        P[te] = normalize(p)
        print(f"  gruppo {k + 1} fatto", flush=True)
    R = expected_points(P, X["v_hyp"].to_numpy(), ft, v_oreb)
    return pd.DataFrame({"chance_id": X["chance_id"], "t_to_end": X["t_to_end"], "R_placebo": R})


def figure(a, band, path):
    m = a["m"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    bins = np.arange(-0.8, 0.8 + 1e-9, 0.02)
    ax.hist(np.clip(m, -0.79, 0.79), bins=bins, color=BLUE, alpha=0.85)
    ax.axvspan(-band, band, color=ORANGE, alpha=0.25, lw=0, label=f"|R - C| < {band:g}")
    ax.axvline(0, color="0.2", lw=1)
    ax.set_xlabel("margin R - C (points; the outer bars collect values beyond \u00b10.8)")
    ax.set_ylabel("states with an allowed shot")
    ax.set_title("(a) Distance from the threshold", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    by = a.groupby("tau").agg(near=("near", "mean"), n=("near", "size"))
    by = by[(by["n"] >= 50) & (by.index >= 1)]       # a 0 s C = 0: nessuna decisione al limite
    ax.plot(by.index, 100 * by["near"], "o-", color=ORANGE, lw=2, ms=4)
    ax.set_xlim(24.5, 0.5)
    ax.set_xticks([24, 20, 15, 10, 5, 1])
    ax.set_ylim(0, None)
    ax.set_xlabel("seconds left on the shot clock")
    ax.set_ylabel(f"% of states with |R - C| < {band:g}")
    ax.set_title("(b) Borderline decisions over the clock", loc="left", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eaeaea")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--band", type=float, default=0.05)
    ap.add_argument("--fixed", type=float, default=1.08, help="soglia fissa migliore (E5)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-placebo", action="store_true")
    args = ap.parse_args()
    k, band = args.k, args.band
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    # ------------------------------------------------------------ dati (come real_outcomes.py)
    df = pd.read_csv(P3 / f"mdp_states_k{k}.csv")
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", "p_shot_rf"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    df["prop"] = df["p_shot_rf"].fillna(0.0)
    df = apply_min_prop(df, "R_rf", df["prop"], args.min_prop)
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    df["Y"] = df["chance_id"].map(realized_value(df, v_oreb, v_pf))
    n_chances = df["chance_id"].nunique()
    print(f"Stati di decisione {len(df):,}, azioni {n_chances:,}, partite {df['game_id'].nunique()}")
    print("Soglie calcolate sulle altre partite (5 gruppi, come E6)...")
    df = pd.concat([df, cross_fit(df, ["rf"], k, A, args.alpha)], axis=1)

    allowed = (df["R_rf"].notna() & (df["shot_available"] == 1)).to_numpy()
    df["m"] = df["R_rf"] - df["C_opt"]
    df["dev"] = allowed & (df["adv_rf"].astype(bool) != (df["shot_taken"] == 1))
    a = df[allowed].copy()
    a["shot"] = (a["shot_taken"] == 1).astype(int)
    a["near"] = a["m"].abs() < band
    a["fascia"] = pd.cut(a["tau"], BANDS, labels=BAND_LABELS)
    a["absbin"] = pd.cut(a["m"].abs(), ABS_BINS, labels=ABS_LABELS, right=False)
    print(f"Stati con tiro ammesso: {len(a):,} (tiri veri {a['shot'].sum():,}); banda |R - C| < {band:g}")

    # ------------------------------------------------------------ 1
    section("1. Quante decisioni stanno vicino alla soglia, e dove")
    rows = []
    for b in (0.025, 0.05, 0.10):
        near_b = a["m"].abs() < b
        lo, hi = boot_share(near_b.astype(float), np.ones(len(a)), a["game_id"], args.n_boot, rng)
        rows.append(dict(banda=b, stati=int(near_b.sum()), quota=near_b.mean(), ic_lo=lo, ic_hi=hi))
    tb = pd.DataFrame(rows)
    print(tb.round(4).to_string(index=False))
    tb.to_csv(OUT / "borderline_bands.csv", index=False)
    q = np.percentile(a["m"].abs(), [10, 25, 50, 75, 90])
    print("\n|R - C|, percentili 10/25/50/75/90: " + " / ".join(f"{v:.3f}" for v in q))
    print(f"Nella banda il modello dice tira nel {a.loc[a['near'], 'adv_rf'].mean():.1%} dei casi, "
          f"i giocatori tirano nel {a.loc[a['near'], 'shot'].mean():.1%} (fuori: "
          f"{a.loc[~a['near'], 'adv_rf'].mean():.1%} e {a.loc[~a['near'], 'shot'].mean():.1%})")
    t1 = a.groupby("fascia", observed=True).agg(
        stati=("near", "size"), quota_al_limite=("near", "mean"), m_medio=("m", "mean"),
        absm_mediano=("m", lambda s: s.abs().median()), modello_tira=("adv_rf", "mean"),
        giocatori_tirano=("shot", "mean"))
    print("\nPer fascia di secondi:\n" + t1.round(3).to_string())
    a.groupby("tau").agg(stati=("near", "size"), quota_al_limite=("near", "mean"),
                         m_medio=("m", "mean")).to_csv(OUT / "borderline_by_tau.csv")
    t2 = a.groupby("cluster").agg(stati=("near", "size"), quota_al_limite=("near", "mean"),
                                  m_medio=("m", "mean"), modello_tira=("adv_rf", "mean"),
                                  giocatori_tirano=("shot", "mean"))
    t2.insert(0, "cluster_descr", [CLUSTER_LABELS.get(c, "") for c in t2.index])
    t2 = t2.sort_values("stati", ascending=False)
    print("\nPer cluster:\n" + t2.round(3).to_string())
    t2.to_csv(OUT / "borderline_by_cluster.csv")
    per_ch = a.groupby("chance_id")["near"].agg(["sum", "size"])
    print(f"\nAzioni con almeno uno stato con tiro ammesso: {len(per_ch):,}; di queste con almeno una "
          f"decisione al limite: {(per_ch['sum'] > 0).mean():.1%}; decisioni al limite per azione "
          f"(media) {per_ch['sum'].mean():.2f} su {per_ch['size'].mean():.2f} stati con tiro ammesso")

    # ------------------------------------------------------------ 2
    section("2. Quanto costano: il vantaggio della politica ottima diviso per distanza dalla soglia")
    print("Lemma della differenza di prestazione: V_ott - V_oss = somma, sugli stati delle azioni giocate,")
    print("di |R - C| dove il giocatore ha fatto il contrario del consiglio (diviso per il numero di azioni).")
    a["dev"] = df.loc[allowed, "dev"].to_numpy()
    a["regret"] = a["m"].abs() * a["dev"]
    tot = a["regret"].sum() / n_chances
    r2 = a.groupby("absbin", observed=False).agg(
        stati=("m", "size"), scostamenti=("dev", "sum"), quota_scostamenti=("dev", "mean"),
        perdita_per_azione=("regret", lambda s: s.sum() / n_chances))
    r2["quota_della_perdita"] = r2["perdita_per_azione"] / tot
    print(f"\nTotale: {tot:.4f} punti per azione (E5, politica ottima - osservata: 0,125, limite superiore)")
    print(r2.round(4).to_string())
    near_loss = a.loc[a["near"], "regret"].sum() / n_chances
    lo, hi = boot_share(a["regret"] * a["near"], a["regret"], a["game_id"], args.n_boot, rng)
    print(f"\nNella banda |R - C| < {band:g}: {near_loss:.4f} punti per azione = {near_loss / tot:.1%} del "
          f"vantaggio [{lo:.1%}; {hi:.1%}], pur essendo il {a.loc[a['dev'], 'near'].mean():.1%} degli "
          f"scostamenti dei giocatori")
    fixed = (a["R_rf"] >= args.fixed)
    dis = fixed != a["adv_rf"].astype(bool)
    print(f"\nSoglia fissa {args.fixed:.2f} (E5: 0,015 punti per azione sotto l'ottima): in disaccordo con "
          f"l'ottima nel {dis.mean():.1%} degli stati con tiro ammesso; di questi il {a.loc[dis, 'near'].mean():.1%} "
          f"e' nella banda (|R - C| mediano nel disaccordo {a.loc[dis, 'm'].abs().median():.3f})")
    r2.to_csv(OUT / "borderline_regret.csv")

    # ------------------------------------------------------------ 3
    section("3. Punti reali: la differenza delle differenze di E6 dentro e fuori dalla banda")
    print("Strati A (fascia di secondi x quinto di propensione), come E6; IC bootstrap per partite.")
    games = a["game_id"].astype("category")
    gidx, G = games.cat.codes.to_numpy().astype(np.int64), len(games.cat.categories)
    pq = pd.qcut(a["prop"].rank(method="first"), 5, labels=False).to_numpy()
    stratum = a["fascia"].cat.codes.to_numpy().astype(np.int64) * 5 + pq
    rows = []
    for name, mask in (("tutti (E6)", np.ones(len(a), bool)), (f"|R - C| < {band:g}", a["near"].to_numpy()),
                       (f"|R - C| >= {band:g}", ~a["near"].to_numpy()),
                       ("|R - C| >= 0,15", (a["m"].abs() >= 0.15).to_numpy())):
        n, s = did_tensor(gidx[mask], G, stratum[mask], 30, a["adv_rf"].to_numpy()[mask].astype(int),
                          a["shot"].to_numpy()[mask], a["Y"].to_numpy()[mask])
        (e_s, e_w, did, _), lo, hi, _ = did_with_ci(n, s, args.n_boot, rng)
        rows.append(dict(gruppo=name, stati=int(mask.sum()), effetto_tira=e_s, effetto_aspetta=e_w,
                         DdD=did, ic_lo=lo[2], ic_hi=hi[2]))
        print(f"{name:<18} stati {mask.sum():>7,}  effetto(tira) {fmt_ci(e_s, lo[0], hi[0])}  "
              f"effetto(aspetta) {fmt_ci(e_w, lo[1], hi[1])}  DdD {fmt_ci(did, lo[2], hi[2])}")
    pd.DataFrame(rows).to_csv(OUT / "borderline_did.csv", index=False)
    print("Lettura: nella banda il modello non sa scegliere, quindi seguire il consiglio non dovrebbe")
    print("cambiare i punti reali (DdD vicina a 0); fuori dalla banda dovrebbe cambiarli (DdD > 0).")

    # ------------------------------------------------------------ 4
    section("4. Placebo: la stessa foresta con un altro seme")
    if args.no_placebo:
        print("(saltato: --no-placebo)")
    else:
        print("Addestramento di 5 foreste (seme diverso) e previsione sugli stati con tiro ammesso...")
        pl = placebo_R(a, SEED + 1)
        a = a.merge(pl, on=["chance_id", "t_to_end"], how="left")
        ok = a["R_placebo"].notna()
        d = (a.loc[ok, "R_placebo"] - a.loc[ok, "R_rf"])
        print(f"R placebo - R: media {d.mean():+.4f}, 5-95% {np.percentile(d, 5):+.4f} / {np.percentile(d, 95):+.4f}")
        adv_pl = a.loc[ok, "R_placebo"] >= a.loc[ok, "C_opt"]
        ch = adv_pl != a.loc[ok, "adv_rf"].astype(bool)
        print(f"Consiglio diverso: {ch.mean():.2%} degli stati ({ch.sum():,})")
        for b in (0.025, band, 0.10):
            print(f"  dei cambi, con |R - C| < {b:g}: {(a.loc[ok][ch]['m'].abs() < b).mean():.1%}")
        print(f"  nella banda cambia il {ch[a.loc[ok, 'near']].mean():.1%} dei consigli, fuori il "
              f"{ch[~a.loc[ok, 'near']].mean():.2%}")

    # ------------------------------------------------------------ 5
    section("5. Il fallo cercato: il difensore addosso")
    ft = ft_from_chances()
    st = pd.read_csv(DATA / "states.csv", usecols=["chance_id", "t_to_end", "def_dist1", "handler_id",
                                                   "dist_basket", "three_zone"], low_memory=False)
    sc = pd.read_csv(DATA / "states_scored.csv", usecols=["chance_id", "t_to_end", "v_hyp", "p_made_rf",
                                                         "p_and_one_rf", "p_fouled_rf"])
    a = a.merge(st, on=["chance_id", "t_to_end"], how="left").merge(sc, on=["chance_id", "t_to_end"], how="left")
    a["p_foul"] = a["p_and_one_rf"] + a["p_fouled_rf"]
    a["ft_pts"] = a["p_and_one_rf"] * ft + a["p_fouled_rf"] * a["v_hyp"] * ft
    a["ft_share"] = a["ft_pts"] / a["R_rf"]
    a["difesa"] = pd.cut(a["def_dist1"], DEF_BANDS, labels=DEF_LABELS, right=False)
    f1 = a.groupby("difesa", observed=True).agg(
        stati=("shot", "size"), giocatori_tirano=("shot", "mean"), R=("R_rf", "mean"),
        p_fallo=("p_foul", "mean"), quota_R_dai_liberi=("ft_share", "mean"),
        modello_tira=("adv_rf", "mean"), al_limite=("near", "mean"))
    f1["punti_reali_se_tira"] = a[a["shot"] == 1].groupby("difesa", observed=True)["Y"].mean()
    f1["punti_reali_se_aspetta"] = a[a["shot"] == 0].groupby("difesa", observed=True)["Y"].mean()
    print(f"Per distanza del difensore piu' vicino (ft), stati con tiro ammesso; liberi al {ft:.1%}:")
    print(f1.round(3).to_string())
    f1.to_csv(OUT / "borderline_foul.csv")

    print("\na) A parita' di R (decile) e di fascia di secondi: i giocatori tirano di piu' quando il")
    print("   fallo e' piu' probabile? (terzo alto contro terzo basso della probabilita' di fallo)")
    rdec = pd.qcut(a["R_rf"].rank(method="first"), 10, labels=False).to_numpy()
    strat = a["fascia"].cat.codes.to_numpy().astype(np.int64) * 10 + rdec
    a["pf_terzo"] = a.groupby(strat)["p_foul"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    sel = a["pf_terzo"].isin([0, 2]).to_numpy()
    for lab, y in (("giocatori (quota di tiri)", a["shot"]), ("modello (quota di 'tira')", a["adv_rf"].astype(float))):
        d, lo, hi = strat_diff(y.to_numpy()[sel], (a["pf_terzo"].to_numpy()[sel] == 2), strat[sel],
                               a["game_id"].to_numpy()[sel], args.n_boot, rng)
        print(f"   {lab:<27} terzo alto - basso: {fmt_ci(d, lo, hi)}")
    close = (a["def_dist1"] < CLOSE).to_numpy()
    if close.sum() > 300:               # terzi ricalcolati DENTRO il sottogruppo "difensore addosso"
        c = a[close]
        sc_ = strat[close]
        t3 = c.groupby(sc_)["p_foul"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
                                                if len(s) >= 3 else pd.Series(1, index=s.index))
        s2 = t3.isin([0, 2]).to_numpy()
        d, lo, hi = strat_diff(c["shot"].to_numpy()[s2], (t3.to_numpy()[s2] == 2), sc_[s2],
                               c["game_id"].to_numpy()[s2], args.n_boot, rng)
        print(f"   solo difensore entro {CLOSE:g} ft ({close.sum():,} stati), giocatori: {fmt_ci(d, lo, hi)}")

    print("\nb) Sui tiri veri: la probabilita' di fallo prevista si realizza? (quinti della previsione)")
    chs = pd.read_csv(DATA / "chances.csv", usecols=["chance_id", "outcome", "foul_type", "and_one", "points",
                                                     "shooter_id"])
    shots_a = a[a["shot"] == 1].merge(chs, on="chance_id", how="left")
    shots_a["fallo_vero"] = ((shots_a["outcome"] == "foul") & (shots_a["foul_type"] == "shooting")) | \
        (shots_a["and_one"] == 1)
    shots_a["quinto"] = pd.qcut(shots_a["p_foul"].rank(method="first"), 5, labels=False) + 1
    cal = shots_a.groupby("quinto").agg(tiri=("p_foul", "size"), p_fallo_prevista=("p_foul", "mean"),
                                        fallo_reale=("fallo_vero", "mean"),
                                        difensore_ft=("def_dist1", "mean"), R=("R_rf", "mean"),
                                        punti_reali=("Y", "mean"))
    print(cal.round(3).to_string())
    cal.to_csv(OUT / "borderline_foul_calib.csv")
    cs = shots_a[shots_a["def_dist1"] < CLOSE]
    print(f"Tiri veri con il difensore entro {CLOSE:g} ft: {len(cs):,}; fallo previsto {cs['p_foul'].mean():.3f}, "
          f"reale {cs['fallo_vero'].mean():.3f}; R medio {cs['R_rf'].mean():.3f} (di cui dai liberi "
          f"{cs['ft_pts'].mean():.3f}), punti reali {cs['Y'].mean():.3f}")

    # ------------------------------------------------------------ 6
    section("6. Esempi")
    names = pd.read_csv(DATA / "player_stats.csv", usecols=["player_id", "name"]).set_index("player_id")["name"]
    endc = chs.set_index("chance_id")

    def tell(r):
        nm = names.get(int(r["handler_id"]), "?") if pd.notna(r["handler_id"]) else "?"
        e = endc.loc[r["chance_id"]] if r["chance_id"] in endc.index else None
        fine = "?" if e is None else f"{e['outcome']}{' (' + str(e['foul_type']) + ')' if isinstance(e['foul_type'], str) else ''}, {e['points']:.0f} punti"
        return (f"  {nm:<22} {r['chance_id']}  {int(r['tau']):>2} s  {r['dist_basket']:4.1f} ft"
                f"{' (da 3)' if r['three_zone'] == 1 else '       '}  difensore {r['def_dist1']:4.1f} ft  "
                f"R {r['R_rf']:.3f}  C {r['C_opt']:.3f}  R-C {r['m']:+.3f}  p_fallo {r['p_foul']:.2f}  "
                f"{'TIRA ' if r['adv_rf'] else 'ASPETTA'} | ha {'tirato   ' if r['shot'] else 'aspettato'} | "
                f"fine azione: {fine}; Y {r['Y']:.2f}")

    mid = a[a["tau"] >= 3]
    for title, rows in (
        ("Al limite, il giocatore ha tirato", mid[(mid["m"].abs() < 0.01) & (mid["shot"] == 1)].head(4)),
        ("Al limite, il giocatore ha aspettato", mid[(mid["m"].abs() < 0.01) & (mid["shot"] == 0)].head(4)),
        (f"Fallo cercato: difensore entro {CLOSE:g} ft, ha tirato, fallo piu' probabile",
         mid[(mid["def_dist1"] < CLOSE) & (mid["shot"] == 1)].nlargest(4, "p_foul")),
    ):
        print(f"\n{title}:")
        for _, r in rows.iterrows():
            print(tell(r))

    figure(a, band, OUT / "fig_borderline.png")
    if REPORT.exists():
        shutil.copy(OUT / "fig_borderline.png", REPORT / "fig_borderline.png")
    print(f"\nScritti i file in {OUT} e la figura fig_borderline.png (anche in report/). "
          f"Tempo: {(time.time() - t0) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
