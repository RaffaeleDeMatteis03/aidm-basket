"""Blocco A, passo 3: iper-ruoli dei giocatori (clustering k-means sulle statistiche di stagione).

Ogni giocatore riceve UN iper-ruolo, cioe' il gruppo di giocatori con statistiche simili
a cui appartiene. Le variabili (FEATURES) descrivono che tipo di giocatore e', non quanto
bene tira: le percentuali al tiro restano fuori (le misura player_skill.py, senza la partita
valutata), cosi' nell'iper-ruolo non entra l'esito dei tiri da prevedere.

Metodo
1. Giocatori usati per stimare i gruppi: almeno MIN_MINUTES minuti in stagione (con pochi
   minuti le statistiche "per 36 minuti" sono troppo rumorose).
2. Ogni variabile e' standardizzata: (valore - media) / deviazione standard, cosi' tutte
   hanno lo stesso peso (altrimenti l'altezza in cm conterebbe piu' di una percentuale).
3. k-means per k = K_MIN..K_MAX (20 avvii, seme fisso). I gruppi sono numerati in ordine di
   altezza media (gruppo 0 = il piu' basso), cosi' i numeri sono leggibili.
4. Tutti i giocatori (anche quelli con pochi minuti) vanno nel gruppo del centroide piu'
   vicino; i loro valori sono prima limitati all'intervallo 1-99 percentile dei giocatori
   usati (un giocatore con 5 minuti e una stoppata non deve avere 7 stoppate per 36 minuti).

Confronto tra i valori di k (come per il clustering degli stati nella fase 3)
* inerzia: distanza quadratica media di un giocatore dal suo centroide (piu' bassa = gruppi
  piu' compatti; scende sempre aumentando k);
* silhouette: da -1 a 1, quanto ogni giocatore e' piu' vicino al suo gruppo che al gruppo
  successivo (piu' alta = gruppi piu' separati);
* stabilita': si rifa' il k-means su campioni "bootstrap" di giocatori (estratti con
  ripetizione) e si confrontano i gruppi con quelli originali con l'indice di Rand corretto
  (ARI: 1 = stessi gruppi, 0 = come a caso). Gruppi stabili non dipendono da pochi giocatori;
* gruppo piu' piccolo (giocatori) e quota minima di tiri del campione per gruppo;
* somiglianza con i ruoli tradizionali G/F/C (ARI);
* riferimento "senza struttura": le stesse misure su dati in cui ogni colonna e' mescolata a
  caso separatamente (ogni variabile ha gli stessi valori, ma i giocatori non esistono piu').
  Se i gruppi veri non fanno meglio di questo riferimento, non sono gruppi reali.
Il criterio decisivo resta il modello del tiro (passo 5): quale k migliora di piu' la
previsione su partite escluse.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/player_roles.py > results/players/player_roles.txt
Scrive data/processed/player_roles.csv (colonne role_k3 ... role_k6),
results/players/roles_scan.csv, results/players/roles_profiles.csv e
results/players/roles_models.joblib (per assegnare l'iper-ruolo a giocatori nuovi).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FEATURES = {
    # attacco
    "usg_pct": "quota dei possessi della squadra conclusi dal giocatore (Kaggle)",
    "ast_pct": "quota dei canestri dei compagni su suo assist (Kaggle)",
    "three_rate": "quota dei suoi tiri presi da 3",
    "rim_rate": "quota dei suoi tiri presi al ferro",
    "ft_rate": "tiri liberi tentati per tiro dal campo",
    "tov36": "palle perse ogni 36 minuti",
    # difesa e rimbalzi
    "oreb_pct": "quota dei rimbalzi offensivi presi quando e' in campo (Kaggle)",
    "dreb_pct": "quota dei rimbalzi difensivi presi quando e' in campo (Kaggle)",
    "stl36": "recuperi ogni 36 minuti",
    "blk36": "stoppate ogni 36 minuti",
    "pf36": "falli commessi ogni 36 minuti",
    # fisico
    "height_cm": "altezza in cm (Kaggle)",
}
# Il peso (Kaggle) e' escluso: correlato 0,84 con l'altezza, toglierlo non cambia i gruppi
# (ARI 0,88 con k = 4) ed e' il dato meno affidabile (un valore unico dichiarato).
MIN_MINUTES = 300
K_MIN, K_MAX = 3, 6      # oltre k = 6 la stabilita' scende sotto 0,6
N_INIT = 20
SEED = 0


def shot_counts(states_path: Path) -> pd.DataFrame | None:
    """Tiri del campione per giocatore, come tiratore e come difensore piu' vicino."""
    if not states_path.exists():
        return None
    s = pd.read_csv(states_path, usecols=["t_to_end", "outcome", "foul_type", "handler_id", "def1_id"])
    shot = (s["t_to_end"] == 0) & (s["outcome"].isin(["shot_made", "shot_missed"])
                                   | ((s["outcome"] == "foul") & (s["foul_type"] == "shooting")))
    s = s[shot]
    a = s["handler_id"].astype(np.int64).value_counts().rename("shots")
    b = s["def1_id"].astype(np.int64).value_counts().rename("shots_defended")
    return pd.concat([a, b], axis=1).fillna(0).rename_axis("player_id").reset_index()


class RoleModel:
    """Tutto cio' che serve per assegnare l'iper-ruolo a un giocatore qualsiasi:
    limiti per variabile, mediane (per i valori mancanti), standardizzazione, centroidi."""

    def __init__(self, fit: pd.DataFrame, features: list[str]):
        self.features = features
        self.lo = fit[features].quantile(0.01)
        self.hi = fit[features].quantile(0.99)
        self.median = fit[features].median()
        self.scaler = StandardScaler().fit(self.prepare_raw(fit))
        self.kmeans: dict[int, KMeans] = {}
        self.relabel: dict[int, np.ndarray] = {}

    def prepare_raw(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features].astype(float).fillna(self.median).clip(self.lo, self.hi, axis=1)
        return x.to_numpy()

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self.prepare_raw(df))

    def fit_k(self, X: np.ndarray, k: int, height: np.ndarray) -> np.ndarray:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)
        # numerazione per altezza media crescente
        order = np.argsort([height[km.labels_ == g].mean() for g in range(k)])
        relabel = np.empty(k, dtype=int)
        relabel[order] = np.arange(k)
        self.kmeans[k], self.relabel[k] = km, relabel
        return relabel[km.labels_]

    def predict(self, df: pd.DataFrame, k: int) -> np.ndarray:
        return self.relabel[k][self.kmeans[k].predict(self.transform(df))]

    def to_dict(self) -> dict:
        """Versione da salvare con joblib (solo oggetti standard, leggibile da ogni script)."""
        return dict(features=self.features, lo=self.lo, hi=self.hi, median=self.median,
                    scaler=self.scaler, kmeans=self.kmeans, relabel=self.relabel)


def assign_roles(df: pd.DataFrame, bundle: dict, k: int) -> np.ndarray:
    """Iper-ruolo (con k gruppi) di ogni riga di df, che deve avere le colonne
    bundle["features"]. bundle = joblib.load("results/players/roles_models.joblib")."""
    f = bundle["features"]
    x = df[f].astype(float).fillna(bundle["median"]).clip(bundle["lo"], bundle["hi"], axis=1)
    lab = bundle["kmeans"][k].predict(bundle["scaler"].transform(x.to_numpy()))
    return bundle["relabel"][k][lab]


def bootstrap_ari(X: np.ndarray, labels: np.ndarray, k: int, n_boot: int) -> float:
    rng = np.random.default_rng(SEED)
    out = []
    for b in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        km = KMeans(n_clusters=k, n_init=5, random_state=b).fit(X[idx])
        out.append(adjusted_rand_score(labels, km.predict(X)))
    return float(np.mean(out))


BLOCKS = {"attacco": ["usg_pct", "ast_pct", "three_rate", "rim_rate", "ft_rate", "tov36"],
          "difesa": ["oreb_pct", "dreb_pct", "stl36", "blk36", "pf36"],
          "fisico": ["height_cm"]}


def feature_variants(fit: pd.DataFrame, main_labels: dict[int, np.ndarray], ks, n_boot: int):
    """Variazioni sulle statistiche fisiche, confrontate con i gruppi principali:
    con il peso, senza l'altezza (solo statistiche di gioco), blocchi attacco / difesa /
    fisico con lo stesso peso totale. Per ogni k: stabilita', somiglianza con i gruppi
    principali (ARI) e altezza media dei gruppi."""
    base = list(FEATURES)
    variants = {
        "con il peso (13 variabili)": (base + ["weight_kg"], None),
        "senza altezza (11, solo statistiche di gioco)": ([f for f in base if f != "height_cm"], None),
        "blocchi attacco/difesa/fisico con lo stesso peso": (
            base, np.array([1 / np.sqrt(len(b)) for f in base for name, b in BLOCKS.items() if f in b])),
    }
    rows = []
    for name, (feats, w) in variants.items():
        X = StandardScaler().fit_transform(fit[feats].astype(float).fillna(fit[feats].median()))
        if w is not None:
            X = X * w
        for k in ks:
            km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)
            h = sorted(fit["height_cm"].groupby(km.labels_).mean().round(0).astype(int))
            rows.append(dict(variante=name, k=k, stabilita=bootstrap_ari(X, km.labels_, k, n_boot),
                             uguale_principale=adjusted_rand_score(main_labels[k], km.labels_),
                             altezze_gruppi=" ".join(map(str, h))))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stats", default="data/processed/player_stats.csv")
    ap.add_argument("--states", default="data/processed/states.csv")
    ap.add_argument("--min-minutes", type=float, default=MIN_MINUTES)
    ap.add_argument("--k-min", type=int, default=K_MIN)
    ap.add_argument("--k-max", type=int, default=K_MAX)
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--out", default="data/processed/player_roles.csv")
    ap.add_argument("--results", default="results/players")
    a = ap.parse_args(argv)
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    feats = list(FEATURES)

    st = pd.read_csv(a.stats)
    fit = st[st["min"] >= a.min_minutes].reset_index(drop=True)
    print("=" * 72 + "\nIPER-RUOLI DEI GIOCATORI (k-means)\n" + "=" * 72)
    print(f"Giocatori nelle statistiche: {len(st)}; usati per stimare i gruppi "
          f"(almeno {a.min_minutes:.0f} minuti): {len(fit)}")
    print("\nVariabili (standardizzate):")
    for f, d in FEATURES.items():
        print(f"   {f:<11} {d}")
    print(f"\nValori mancanti tra i giocatori usati: {int(fit[feats].isna().sum().sum())}")

    corr = fit[feats].corr()
    pairs = [(corr.iloc[i, j], feats[i], feats[j]) for i in range(len(feats))
             for j in range(i + 1, len(feats))]
    pairs.sort(key=lambda t: -abs(t[0]))
    print("Coppie di variabili piu' correlate (le variabili \"da lungo\" si muovono insieme, "
          "quindi la taglia pesa piu' delle altre):")
    for r, f1, f2 in pairs[:8]:
        print(f"   {f1:<11} {f2:<11} {r:+.2f}")

    model = RoleModel(fit, feats)
    X = model.transform(fit)
    height = fit["height_cm"].to_numpy()
    shots = shot_counts(Path(a.states))
    st_all = st.copy()
    if shots is not None:
        st_all = st_all.merge(shots, on="player_id", how="left").fillna(
            {"shots": 0, "shots_defended": 0})
    has_pos = fit["pos3"].notna() if "pos3" in fit else pd.Series(False, index=fit.index)

    scan, profiles, main_labels = [], [], {}
    for k in range(a.k_min, a.k_max + 1):
        lab = model.fit_k(X, k, height)
        main_labels[k] = lab
        km = model.kmeans[k]
        st_all[f"role_k{k}"] = model.predict(st_all, k)
        row = dict(k=k, inertia=km.inertia_ / len(X), silhouette=silhouette_score(X, lab),
                   stability_ari=bootstrap_ari(X, km.labels_, k, a.n_boot),
                   smallest_group=int(np.bincount(lab, minlength=k).min()),
                   ari_vs_GFC=adjusted_rand_score(fit.loc[has_pos, "pos3"], lab[has_pos.to_numpy()])
                   if has_pos.any() else np.nan)
        if shots is not None:
            for c, name in [("shots", "min_shot_share"), ("shots_defended", "min_def_share")]:
                sh = st_all.groupby(f"role_k{k}")[c].sum().reindex(range(k), fill_value=0)
                row[name] = sh.min() / sh.sum()
        # riferimento senza struttura: colonne mescolate separatamente
        rng = np.random.default_rng(SEED)
        Xs = np.column_stack([rng.permutation(c) for c in X.T])
        kms = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Xs)
        row["silhouette_shuffled"] = silhouette_score(Xs, kms.labels_)
        row["stability_shuffled"] = bootstrap_ari(Xs, kms.labels_, k, a.n_boot)
        scan.append(row)

        # profilo dei gruppi: medie nelle unita' originali
        f2 = fit.assign(role=lab)
        prof = f2.groupby("role")[feats].mean()
        prof.insert(0, "players", f2.groupby("role").size())
        prof.insert(1, "minutes", f2.groupby("role")["min"].sum().round(0))
        if shots is not None:
            sh = st_all.groupby(f"role_k{k}")["shots"].sum().reindex(range(k), fill_value=0)
            prof.insert(2, "shot_share", sh / sh.sum())
        if "pos3" in f2:
            for p in ["G", "F", "C"]:
                prof[f"pos_{p}"] = f2.groupby("role")["pos3"].apply(lambda s: (s == p).mean())
        prof["examples"] = f2.sort_values("min", ascending=False).groupby("role")["name"].apply(
            lambda s: ", ".join(s.head(4)))
        prof.insert(0, "k", k)
        profiles.append(prof.reset_index())

    scan = pd.DataFrame(scan)
    print("\n" + "=" * 72 + "\nCONFRONTO TRA I VALORI DI k\n" + "=" * 72)
    print("inerzia = distanza quadratica media dal centroide (in deviazioni standard al quadrato);")
    print("silhouette, stabilita' (ARI bootstrap) e somiglianza con G/F/C (ARI) vanno da 0 a 1;")
    print("quota minima = quota dei tiri del campione nel gruppo con meno tiri;")
    print("_mescolate = stesse misure con le colonne mescolate a caso (nessuna struttura).")
    show = scan.rename(columns={"inertia": "inerzia", "stability_ari": "stabilita",
                                "smallest_group": "gruppo_min", "ari_vs_GFC": "simile_GFC",
                                "min_shot_share": "quota_min_tiri", "min_def_share": "quota_min_difesi",
                                "silhouette_shuffled": "silhouette_mescolate",
                                "stability_shuffled": "stabilita_mescolate"})
    print(show.round(3).to_string(index=False))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    profiles = pd.concat(profiles, ignore_index=True)
    print("\n" + "=" * 72 + "\nPROFILI DEI GRUPPI (medie dei giocatori usati; gruppi in ordine di altezza)\n"
          + "=" * 72)
    num = ["players", "shot_share"] + feats + [c for c in profiles if c.startswith("pos_")]
    num = [c for c in num if c in profiles]
    for k in range(a.k_min, a.k_max + 1):
        p = profiles[profiles["k"] == k].set_index("role")
        print(f"\nk = {k}")
        print(p[num].round(2).to_string())
        for g, ex in p["examples"].items():
            print(f"   gruppo {g}: {ex}")

    print("\n" + "=" * 72 + "\nVARIANTI SULLE STATISTICHE FISICHE\n" + "=" * 72)
    print("uguale_principale = ARI con i gruppi principali (1 = identici); altezze in cm, "
          "media per gruppo")
    var = feature_variants(fit, main_labels, range(a.k_min, a.k_max + 1), a.n_boot)
    print(var.round(3).to_string(index=False))
    h_main = {k: " ".join(map(str, sorted(fit["height_cm"].groupby(main_labels[k]).mean()
                                          .round(0).astype(int)))) for k in main_labels}
    print("Gruppi principali, altezze: " + "; ".join(f"k={k}: {h}" for k, h in h_main.items()))
    var.to_csv(res / "roles_variants.csv", index=False)

    profiles.to_csv(res / "roles_profiles.csv", index=False)
    scan.to_csv(res / "roles_scan.csv", index=False)
    keep = ["player_id", "name", "min", "pos3"] + [f"role_k{k}" for k in range(a.k_min, a.k_max + 1)]
    out = st_all[[c for c in keep if c in st_all]].copy()
    out.insert(3, "used_for_fit", (out["min"] >= a.min_minutes).astype(int))
    out.to_csv(a.out, index=False)
    bundle = model.to_dict()
    joblib.dump(bundle, res / "roles_models.joblib")
    # controllo: il file salvato riassegna gli stessi iper-ruoli
    re_k = a.k_max
    same = (assign_roles(st_all, joblib.load(res / "roles_models.joblib"), re_k)
            == st_all[f"role_k{re_k}"].to_numpy()).mean()
    print(f"\nControllo del file salvato: iper-ruoli riassegnati uguali (k = {re_k}): {same:.1%}")
    print(f"\nScritti {a.out}, {res / 'roles_scan.csv'}, {res / 'roles_profiles.csv'}, "
          f"{res / 'roles_models.joblib'}")


if __name__ == "__main__":
    main()
