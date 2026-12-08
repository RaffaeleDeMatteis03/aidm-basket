"""Blocco A: che cosa aggiungono le variabili dei giocatori al modello del tiro (tabella M0-M4).

Ogni modello aggiunge un blocco di variabili al precedente (player_features.py):
    M0      le 15 variabili di posizione, difesa e rimbalzo
    M1      + abilita' al tiro del portatore nella zona del tiro (shooter_p_zone)
    M2      + secondi con la palla (touch_sec)
    M3      + altezza del portatore e del difensore piu' vicino, e la differenza
    M4-k    + iper-ruoli del portatore e del difensore, con k = 3, 4, 5, 6 gruppi
Confronti:
    M1-own  come M1 ma con la percentuale da 2 complessiva (senza la divisione al ferro)
    M1-full come M1 ma con l'abilita' calcolata ANCHE sulla partita valutata: se risulta
            molto migliore di M1, la differenza e' la fuga di informazione evitata
    M4-pos  come M4 ma con i ruoli tradizionali G/F/C invece degli iper-ruoli

Tutti i modelli sono la foresta finale (shot_model.FOREST_PARAMS) con la stessa
validazione per partita (5 gruppi). Per ogni modello: log-loss, Brier, AUC di canestro,
fallo e rimbalzo offensivo, errore medio di calibrazione di R tra i decili.

Le differenze di log-loss sono piccole, quindi si misura anche la loro incertezza:
bootstrap sulle partite (si estraggono 100 partite con ripetizione e si ricalcola la
differenza media della log-loss per tiro, 2.000 volte). Intervallo al 95%: se non
contiene 0, la differenza non e' dovuta alle partite capitate nel campione.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/player_ablation.py > results/players/ablation.txt
Circa 1-2 minuti per modello (12 modelli). Scrive results/players/ablation.csv,
results/players/ablation_logloss_per_shot.csv e results/players/importance.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from player_features import add_player_features
from shot_model import (AND1, CLASSES, FOUL, MADE, MISS_D, MISS_O, clean_features,
                        estimate_ft_pct, expected_points, load_shots, load_v_oreb, make_forest,
                        model_features, oof_predict)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT = Path("results/players")
N_BOOT = 2000
SEED = 0

M3 = ["skill", "touch", "size"]
CONFIGS = [
    # nome, blocchi, abilita' senza la partita valutata, modello di confronto
    ("M0", [], True, None),
    ("M1", ["skill"], True, "M0"),
    ("M1-own", ["skill_own"], True, "M1"),
    ("M1-full", ["skill"], False, "M1"),
    ("M2", ["skill", "touch"], True, "M1"),
    ("M3", M3, True, "M2"),
    ("M4-k3", M3 + ["roles3"], True, "M3"),
    ("M4-k4", M3 + ["roles4"], True, "M3"),
    ("M4-k5", M3 + ["roles5"], True, "M3"),
    ("M4-k6", M3 + ["roles6"], True, "M3"),
    ("M4-pos", M3 + ["pos"], True, "M3"),
]


def per_shot_logloss(P, y):
    return -np.log(P[np.arange(len(y)), y])


def calib_error(P, y, v, ft, v_oreb):
    """Scarto medio |previsto - osservato| di R tra i 10 decili; e i due decili estremi."""
    Y = np.eye(len(CLASSES))[y]
    r_hat, r_obs = expected_points(P, v, ft, v_oreb), expected_points(Y, v, ft, v_oreb)
    b = pd.qcut(r_hat, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"b": b, "p": r_hat, "o": r_obs}).groupby("b").mean()
    return ((t["p"] - t["o"]).abs().mean(), f"{t['p'].iloc[0]:.2f}/{t['o'].iloc[0]:.2f}",
            f"{t['p'].iloc[-1]:.2f}/{t['o'].iloc[-1]:.2f}")


def metrics(P, y, v, ft, v_oreb):
    Y = np.eye(len(CLASSES))[y]
    make = P[:, MADE] + P[:, AND1]
    foul = P[:, AND1] + P[:, FOUL]
    miss = (y == MISS_D) | (y == MISS_O)
    p_oreb = P[:, MISS_O] / (P[:, MISS_D] + P[:, MISS_O])
    err, lo, hi = calib_error(P, y, v, ft, v_oreb)
    return {"log_loss": per_shot_logloss(P, y).mean(),
            "brier": np.mean(np.sum((P - Y) ** 2, axis=1)),
            "AUC_canestro": roc_auc_score(np.isin(y, [MADE, AND1]), make),
            "AUC_fallo": roc_auc_score(np.isin(y, [AND1, FOUL]), foul),
            "AUC_oreb_errori": roc_auc_score(y[miss] == MISS_O, p_oreb[miss]),
            "err_R": err, "decile_basso": lo, "decile_alto": hi}


def boot_diff(ll_a, ll_b, games, n_boot=N_BOOT, seed=SEED):
    """Differenza media della log-loss per tiro (a - b), con intervallo bootstrap sulle partite."""
    d = pd.DataFrame({"g": games, "d": ll_a - ll_b}).groupby("g")["d"].agg(["sum", "size"])
    s, n = d["sum"].to_numpy(), d["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return s.sum() / n.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="solo questi modelli, es. M0,M1 (per prova)")
    ap.add_argument("--trees", type=int, default=400)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    configs = CONFIGS if a.only is None else [c for c in CONFIGS if c[0] in a.only.split(",")]

    report = []
    df = clean_features(load_shots(), report)
    df_loo = add_player_features(df, loo=True)
    df_full = add_player_features(df, loo=False)
    y, v, g = df["y"].to_numpy(), df["v"].to_numpy(), df["game_id"].to_numpy()
    ft = estimate_ft_pct(df)[0]
    v_oreb = load_v_oreb()

    print("=" * 72 + "\nVARIABILI DEI GIOCATORI NEL MODELLO DEL TIRO (foresta, 5 gruppi di partite)\n"
          + "=" * 72)
    print(f"Tiri: {len(df):,}   partite: {len(set(g))}")
    print(f"Foresta: {a.trees} alberi, parametri di shot_model.FOREST_PARAMS")

    rows, ll = [], {}
    for name, blocks, loo, _ in configs:
        t0 = time.time()
        feats = model_features(blocks)
        data = df_loo if loo else df_full
        X = data[feats]
        P = oof_predict(lambda: make_forest(n_estimators=a.trees), X, y, g)
        ll[name] = per_shot_logloss(P, y)
        r = {"modello": name, "blocchi": "+".join(blocks) or "-", "n_variabili": len(feats),
             **metrics(P, y, v, ft, v_oreb)}
        rows.append(r)
        print(f"  {name:<8} variabili {len(feats):>2}  log-loss {r['log_loss']:.4f}  "
              f"AUC canestro {r['AUC_canestro']:.3f}  err R {r['err_R']:.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)

    res = pd.DataFrame(rows)
    # differenze di log-loss con intervallo bootstrap
    ref_of = {c[0]: c[3] for c in configs}
    for i, r in res.iterrows():
        for col, ref in (("vs_M0", "M0"), ("vs_precedente", ref_of[r["modello"]])):
            if ref is None or ref not in ll or ref == r["modello"]:
                continue
            d, lo, hi = boot_diff(ll[r["modello"]], ll[ref], g)
            res.loc[i, col] = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            if col == "vs_precedente":
                res.loc[i, "rispetto_a"] = ref

    pd.set_option("display.width", 250)
    print("\n" + "=" * 72 + "\nRISULTATI (fuori campione per partita)\n" + "=" * 72)
    cols = ["modello", "n_variabili", "log_loss", "brier", "AUC_canestro", "AUC_fallo",
            "AUC_oreb_errori", "err_R", "decile_basso", "decile_alto"]
    print(res[cols].round(4).to_string(index=False))
    print("\nDifferenza di log-loss per tiro (negativa = meglio), intervallo bootstrap al 95% "
          "sulle partite:")
    for c in ["vs_precedente", "vs_M0"]:
        if c not in res:
            res[c] = np.nan
    print(res[["modello", "rispetto_a", "vs_precedente", "vs_M0"]].fillna("").to_string(index=False))
    print("(err_R = scarto medio |previsto - osservato| dei punti attesi R tra i decili; "
          "decili: previsto/osservato)")

    res.to_csv(OUT / "ablation.csv", index=False)
    pd.DataFrame(ll).assign(game_id=g).to_csv(OUT / "ablation_logloss_per_shot.csv", index=False)

    # importanza delle variabili nel modello piu' completo con gli iper-ruoli a 4 gruppi
    big = next((c for c in configs if c[0] == "M4-k4"), configs[-1])
    feats = model_features(big[1])
    m = make_forest(n_estimators=a.trees).fit(df_loo[feats], y)
    imp = pd.Series(m.feature_importances_, index=feats)
    grouped = imp.groupby(lambda f: f.rsplit("_", 1)[0] if "_role_" in f or "_pos_" in f else f).sum()
    grouped = grouped.sort_values(ascending=False)
    print(f"\nImportanza delle variabili ({big[0]}, diminuzione media dell'impurita'; "
          "le variabili 0/1 dei ruoli sono sommate):")
    for f, val in grouped.items():
        print(f"   {f:<26} {val:.3f}")
    grouped.rename("importanza").to_csv(OUT / "importance.csv")
    print(f"\nScritti {OUT / 'ablation.csv'}, {OUT / 'ablation_logloss_per_shot.csv'}, "
          f"{OUT / 'importance.csv'}")


if __name__ == "__main__":
    main()
