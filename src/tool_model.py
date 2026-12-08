"""Blocco C: il modello "su cui giocare" dello strumento interattivo (il "cervello" dell'app).

Che cosa fa
-----------
  python src/tool_model.py build
      Addestra su TUTTE le 100 partite i modelli finali e li salva, con tutto il resto che
      serve per decidere, in results/tool/tool_model.joblib:
        - il modello del tiro (foresta 20/5, 17 variabili: M2) -> probabilita' dei 5 esiti, R;
        - il modello di propensione (foresta della fase 3)    -> vincolo del 5%;
        - k-means delle celle (scaler, centri, variabili, PESI della difesa x2) -> cluster;
        - le soglie C_tau(c) della politica ottima (thresholds_k12_p0.05.csv, solve_mdp.py);
        - le transizioni tra celle P_k12_p0.05.npy e il valore del fallo personale per
          secondo (per la simulazione dell'azione);
        - il profilo dei cluster (clusters_k12.csv), per descriverli a parole;
        - liberi (FT%), valore del rimbalzo offensivo, distanza massima di tiro, mediane;
        - i giocatori della stagione: nome, squadre, tiri e percentuali corrette per zona;
        - un riferimento per dire quanto una situazione e' INSOLITA (rarity_reference): 30.000
          momenti veri con un giocatore in possesso di palla nella meta' campo d'attacco,
          descritti dalle 13 variabili spaziali dei modelli; per una situazione nuova si misura
          la distanza media dai 10 momenti veri piu' simili e la si confronta con quella dei
          momenti veri (percentile). Sopra il 95% "insolita", sopra il 99% "lontana dai dati".
  python src/tool_model.py demo
      Carica il file e applica decide() a stati veri: controlla che cluster e soglie
      coincidano con la catena (mdp_states_k12.csv) e che R sia vicino; poi sceglie esempi
      tipici (tiro netto, attesa netta, decisioni AL LIMITE, falli "cercati", tiri inusuali)
      e li scrive, con le posizioni di tutti i giocatori, in results/tool/examples.json
      (insieme a 300 stati veri a caso): l'app li carica con un clic.

Come si usa da un'altra parte (lo strumento)
-------------------------------------------
    from tool_model import load_bundle, features_from_positions, decide
    b = load_bundle()
    s = features_from_positions(ball=(20, 30, 4), attackers=[(18, 31), ...5], defenders=[...5],
                                shot_clock=9.4, handler_speed=6.0, sec_with_ball=2)
    print(decide(s, b))
Coordinate in piedi, campo 94 x 50, attacco verso il canestro di SINISTRA in (5.25, 25)
(come nel dataset: le azioni sono specchiate). L'attaccante con la palla e' il piu' vicino
alla palla. L'abilita' del tiratore si puo' dare in tre modi: id di un giocatore della
stagione (player_id), percentuali proprie (p3, p_rim, p_mid, gia' "corrette"), oppure tiri
segnati/tentati per zona (made3, att3, ...), corretti con la stessa formula del report.

Secondi con la palla: sec_with_ball conta anche il secondo attuale (1 = l'ha appena
ricevuta). Il modello del tiro usa touch_sec = sec_with_ball - 1 (i secondi PRIMA dello
stato, come touch_time.py), senza limite; la propensione usa sec_with_ball limitato a 10
(come shot_propensity.py, che e' stata addestrata cosi').

Il consiglio
------------
  "tiro non disponibile"  senza palla, nella propria meta' campo o troppo lontano;
  "tiro inusuale"         propensione < 5%: i giocatori non tirano quasi mai in situazioni
                          cosi', R non e' verificabile (vincolo di E3/E5): si aspetta;
  "indifferente"          |R - C| < INDIFF (0,05 punti): entro il rumore della foresta (il
                          solo seme sposta R di +-0,05; limite "Borderline decisions");
  "tira" / "aspetta"      altrimenti, R >= C oppure R < C.

Il file salvato puo' pesare decine di MB (le foreste): non va su GitHub (blocco D: .gitignore);
si rigenera con "build" in pochi minuti.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DATA = Path("data/processed")
P3 = Path("results/phase3")
OUT = Path("results/tool")
BUNDLE = OUT / "tool_model.joblib"
EXAMPLES = OUT / "examples.json"
K = 12
T = 24
MIN_PROP = 0.05
INDIFF = 0.05              # punti: sotto questo |R - C| il consiglio e' "indifferente"
MAX_SEC_BALL = 10          # come shot_propensity.py (solo per la propensione)
BASKET = np.array([5.25, 25.0])
COURT_X = 94.0
THREE_RADIUS, CORNER_Y, CORNER_X = 23.75, 22.0, 14.0
HAS_BALL_DIST, HAS_BALL_Z = 4.0, 11.0
NEAR_RIM = 10.0
CLASSES = ["missed_dreb", "missed_oreb", "made", "and_one", "fouled"]
ZONES = ("3", "rim", "mid")
N_RANDOM_EXAMPLES = 300
# ordine dei cluster negli esempi "tipo di situazione": prima la meta' campo d'attacco
CLUSTER_ORDER = [5, 7, 6, 11, 2, 8, 9, 0, 10, 1, 3, 4]
# "Quanto e' insolita" una situazione: distanza media dai 10 momenti veri piu' simili
RARITY_FEATURES = ["dist_basket", "angle", "def_dist1", "def_dist2", "n_def_closer_to_basket",
                   "handler_speed", "mate_open_best", "mate_open_none", "mate_open_mean",
                   "n_off_near_rim", "n_def_near_rim", "off_best_dist_rim", "reb_edge"]
RARITY_K, RARITY_REF, RARITY_CAL = 10, 30000, 5000


# --------------------------------------------------------------------------- build
def _players_table(prior):
    """Giocatori della stagione: nome, squadre, tiri per zona e percentuali corrette."""
    season = pd.read_csv(DATA / "player_shooting.csv")
    names = pd.read_csv(DATA / "player_stats.csv", usecols=["player_id", "name", "min"])
    out = season.merge(names, on="player_id", how="left")
    track = DATA / "players_tracking.csv"
    if track.exists():
        teams = pd.read_csv(track, usecols=["player_id", "teams"])
        out = out.merge(teams, on="player_id", how="left")
    else:
        out["teams"] = ""
    out["name"] = out["name"].fillna(out["player_id"].astype(str))
    out["teams"] = out["teams"].fillna("")
    for z in ZONES:
        m, p0 = prior[f"m{z}"], prior[f"p{z}_league"]
        out[f"p_{z}"] = (out[f"made{z}"] + m * p0) / (out[f"att{z}"] + m)
    cols = ["player_id", "name", "teams", "min"] + \
        [f"{a}{z}" for z in ZONES for a in ("made", "att")] + [f"p_{z}" for z in ZONES]
    return out[cols].sort_values("name").reset_index(drop=True)


def rarity_reference(seed=0):
    """Riferimento per la "rarita'" di una situazione (vedi RARITY_FEATURES).

    Momenti veri con un giocatore che ha la palla nella meta' campo d'attacco; le variabili
    sono standardizzate (media 0, deviazione 1) cosi' che ognuna pesi uguale. Un campione di
    30.000 fa da riferimento; su altri 5.000 si misura la distanza media dai 10 piu' simili
    del riferimento: la loro distribuzione dice che cosa e' "normale"."""
    from sklearn.neighbors import NearestNeighbors
    from shot_model import add_rebound_features
    base = [f for f in RARITY_FEATURES if f not in
            ("mate_open_none", "n_off_near_rim", "n_def_near_rim", "off_best_dist_rim", "reb_edge")]
    pos = [f"{p}{i}_{a}" for p, rng in (("off", range(2, 6)), ("def", range(1, 6))) for i in rng for a in "xy"]
    st = pd.read_csv(DATA / "states.csv", low_memory=False,
                     usecols=["has_ball", "frontcourt"] + base + pos)
    st = st[(st["has_ball"] == 1) & (st["frontcourt"] == 1)].reset_index(drop=True)
    st["handler_speed"] = st["handler_speed"].fillna(st["handler_speed"].median())
    st["mate_open_none"] = st["mate_open_best"].isna().astype(int)
    st["mate_open_best"] = st["mate_open_best"].fillna(0.0)
    st = add_rebound_features(st)
    X = st[RARITY_FEATURES].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    X = X[ok]
    lo, hi = np.quantile(X, 0.005, axis=0), np.quantile(X, 0.995, axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_ref = min(RARITY_REF, int(0.8 * len(X)))          # pochi dati (prove): 80% / 20%
    ref, cal = X[idx[:n_ref]], X[idx[n_ref:n_ref + RARITY_CAL]]
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    sd[sd == 0] = 1.0
    nn = NearestNeighbors(n_neighbors=RARITY_K).fit((ref - mu) / sd)
    d_cal = nn.kneighbors((cal - mu) / sd)[0].mean(axis=1)
    print(f"Rarita': {len(X):,} momenti veri con la palla nella meta' campo d'attacco; riferimento "
          f"{len(ref):,}, controllo {len(cal):,}. Distanza media dai {RARITY_K} piu' simili: mediana "
          f"{np.median(d_cal):.2f}, 95% {np.quantile(d_cal, .95):.2f}, 99% {np.quantile(d_cal, .99):.2f}")
    return dict(features=list(RARITY_FEATURES), mean=mu, std=sd, nn=nn, k=RARITY_K,
                cal=np.sort(d_cal), lo=lo, hi=hi, n_states=int(len(X)))


def build():
    from player_features import add_player_features
    from score_states import DIST_QUANTILE
    from shot_model import (PLAYER_BLOCKS, clean_features, estimate_ft_pct, load_shots,
                            load_v_oreb, make_forest, model_features)
    from shot_propensity import FEATURES as PROP_FEATURES
    from shot_propensity import forest as prop_forest
    from shot_propensity import load as prop_load

    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    shots = clean_features(load_shots(), report)
    for line in report:
        print(line)
    ft, made, att = estimate_ft_pct(shots)
    v_oreb = load_v_oreb()
    feats = model_features(PLAYER_BLOCKS)
    shots = add_player_features(shots, loo=False)      # nello strumento: abilita' della stagione
    print(f"Modello del tiro: {len(shots):,} tiri, {len(feats)} variabili: {', '.join(feats)}")
    shot_model = make_forest()
    shot_model.fit(shots[feats], shots["y"].to_numpy())

    d = prop_load()
    print(f"Modello di propensione: {len(d):,} stati con tiro disponibile, variabili: "
          f"{', '.join(PROP_FEATURES)}")
    prop_model = prop_forest()
    prop_model.fit(d[PROP_FEATURES], d["shot_taken"].to_numpy())

    km = joblib.load(P3 / f"kmeans_k{K}.joblib")
    thr = pd.read_csv(P3 / f"thresholds_k{K}_p{MIN_PROP:g}.csv", index_col="tau")
    C = thr[[f"c{c}" for c in range(K)]].to_numpy()
    P = np.load(P3 / f"P_k{K}_p{MIN_PROP:g}.npy")
    pf = json.loads((P3 / "pf_value.json").read_text())
    clusters = pd.read_csv(P3 / f"clusters_k{K}.csv")
    prior = json.loads((DATA / "player_skill_prior.json").read_text())
    season = pd.read_csv(DATA / "player_shooting.csv").set_index("player_id")
    players = _players_table(prior)
    # valori per riempire una variabile del k-means mancante (mediane sugli stati di decisione)
    mdp = pd.read_csv(P3 / f"mdp_states_k{K}.csv", usecols=["chance_id", "t_to_end"])
    cols = pd.read_csv(DATA / "states.csv", nrows=0).columns
    need = [c for c in km["features"] if c in cols]
    states = pd.read_csv(DATA / "states.csv", low_memory=False, usecols=["chance_id", "t_to_end"] + need)
    states = states.merge(mdp, on=["chance_id", "t_to_end"])
    cluster_fill = {c: float(states[c].median()) for c in need}
    rarity = rarity_reference()

    bundle = dict(
        shot_model=shot_model, shot_features=feats, ft=float(ft), v_oreb=float(v_oreb),
        dist_max=float(shots["dist_basket"].quantile(DIST_QUANTILE)),
        speed_median=float(shots["handler_speed"].median()),
        prop_model=prop_model, prop_features=list(PROP_FEATURES),
        kmeans=km, cluster_fill=cluster_fill, C=C, k=K, T=T, min_prop=MIN_PROP, indiff=INDIFF,
        P=P, v_pf=np.asarray(pf["V_pf_by_tau"], float), clusters=clusters,
        skill_season=season, skill_prior=prior, players=players, rarity=rarity,
        info=dict(ft_made=int(made), ft_att=int(att), n_shots=int(len(shots)),
                  n_prop_states=int(len(d))))
    joblib.dump(bundle, BUNDLE, compress=3)
    size = BUNDLE.stat().st_size / 2**20
    print(f"\nFT% {ft:.3f}  V_oreb {v_oreb:.3f}  distanza massima di tiro {bundle['dist_max']:.1f} ft")
    print(f"Soglie C: {C.shape[0]} secondi x {C.shape[1]} cluster (da {P3 / f'thresholds_k{K}_p{MIN_PROP:g}.csv'})")
    print(f"Transizioni: {P.shape}; giocatori nel menu: {len(players)}")
    print(f"Scritto {BUNDLE} ({size:.1f} MB)")


def load_bundle(path=BUNDLE, n_jobs=1):
    """Carica il pacchetto. n_jobs = 1: per un solo stato alla volta la foresta e' piu'
    veloce su un processore (avviare i processi paralleli costa piu' della previsione)."""
    b = joblib.load(path)
    for m in ("shot_model", "prop_model"):
        b[m].n_jobs = n_jobs
    return b


# ------------------------------------------------------------------- dalle posizioni
def _is_three(x, y):
    dy = abs(y - BASKET[1])
    if x <= CORNER_X:
        return dy >= CORNER_Y
    return float(np.hypot(x - BASKET[0], dy)) >= THREE_RADIUS


def features_from_positions(ball, attackers, defenders, shot_clock, handler_speed=None,
                            sec_with_ball=1, handler=None, **player):
    """Le variabili di uno stato (come features.py) da posizioni gia' "specchiate".

    ball = (x, y, z); attackers, defenders = 5 coppie (x, y); handler = indice dell'attaccante
    con la palla (di default il piu' vicino alla palla). shot_clock = secondi rimasti sui 24.
    sec_with_ball = da quanti secondi (compreso questo) il portatore ha la palla.
    player = abilita' del portatore: player_id=..., oppure p3/p_rim/p_mid, oppure madeX/attX."""
    ball = np.asarray(ball, float)
    off, deff = np.asarray(attackers, float), np.asarray(defenders, float)
    if off.shape != (5, 2) or deff.shape != (5, 2):
        raise ValueError("servono 5 attaccanti e 5 difensori (x, y)")
    d_ball = np.hypot(*(off - ball[:2]).T)
    h = int(np.argmin(d_ball)) if handler is None else int(handler)
    hp = off[h]
    has_ball = bool(d_ball[h] < HAS_BALL_DIST and (ball[2] if len(ball) > 2 else 4.0) < HAS_BALL_Z)
    d_basket = float(np.hypot(*(hp - BASKET)))
    d_def = np.hypot(*(deff - hp).T)
    d_order = np.argsort(d_def)
    def_basket = np.hypot(*(deff - BASKET).T)
    mates = [m for m in range(5) if m != h]
    m_open = np.array([np.hypot(*(deff - off[m]).T).min() for m in mates])
    m_dist = np.array([np.hypot(*(off[m] - BASKET)) for m in mates])
    in_range = m_dist <= 28.0
    best_open = float(m_open[int(np.argmax(np.where(in_range, m_open, -1.0)))]) if in_range.any() else np.nan
    s = dict(
        handler=h, has_ball=int(has_ball), frontcourt=int(ball[0] < COURT_X / 2),
        ball_x=float(ball[0]), ball_y=float(ball[1]),
        dist_basket=d_basket,
        angle=float(np.degrees(np.arctan2(abs(hp[1] - BASKET[1]), max(hp[0] - BASKET[0], 1e-6)))),
        three_zone=int(_is_three(*hp)),
        def_dist1=float(d_def[d_order[0]]), def_dist2=float(d_def[d_order[1]]),
        n_def_closer_to_basket=int((def_basket < d_basket).sum()),
        mate_open_best=best_open, mate_open_mean=float(m_open.mean()),
        handler_speed=np.nan if handler_speed is None else float(handler_speed),
        shot_clock=float(shot_clock), sec_with_ball=int(sec_with_ball))
    for k, m in enumerate(mates, 2):             # rimbalzo: compagni del portatore
        s[f"off{k}_x"], s[f"off{k}_y"] = float(off[m, 0]), float(off[m, 1])
    for k, m in enumerate(d_order, 1):
        s[f"def{k}_x"], s[f"def{k}_y"] = float(deff[m, 0]), float(deff[m, 1])
    s.update(player)
    return s


# ------------------------------------------------------------------------- decide
def _given(x):
    return x is not None and not pd.isna(x)


def _skill(s, b):
    """Abilita' del portatore nella zona del tiro: shooter_p_zone."""
    prior = b["skill_prior"]
    zone = "3" if s["three_zone"] == 1 else ("rim" if s["dist_basket"] <= prior["rim_zone_ft"] else "mid")
    key = {"3": "p3", "rim": "p_rim", "mid": "p_mid"}[zone]
    if _given(s.get(key)):
        return float(s[key]), "percentuale data", zone
    m, p0 = prior[f"m{zone}"], prior[f"p{zone}_league"]
    if _given(s.get(f"att{zone}")):
        return (s.get(f"made{zone}", 0) + m * p0) / (s[f"att{zone}"] + m), "tiri dati (corretti)", zone
    pid = s.get("player_id")
    if _given(pid) and int(pid) in b["skill_season"].index:
        r = b["skill_season"].loc[int(pid)]
        return (r[f"made{zone}"] + m * p0) / (r[f"att{zone}"] + m), "giocatore della stagione", zone
    return p0, "media della lega", zone


def _rebound(s):
    """Variabili sul rimbalzo (come shot_model.add_rebound_features); 0/50 se mancano posizioni."""
    def dist(prefix, i):
        x, y = s.get(f"{prefix}{i}_x"), s.get(f"{prefix}{i}_y")
        return np.nan if not (_given(x) and _given(y)) else float(np.hypot(x - BASKET[0], y - BASKET[1]))
    off = np.array([dist("off", i) for i in range(2, 6)], float)
    de = np.array([dist("def", i) for i in range(1, 6)], float)
    ob = np.nanmin(np.where(np.isnan(off), np.inf, off))
    db = np.nanmin(np.where(np.isnan(de), np.inf, de))
    return dict(n_off_near_rim=int((off < NEAR_RIM).sum()), n_def_near_rim=int((de < NEAR_RIM).sum()),
                off_best_dist_rim=ob if np.isfinite(ob) else 50.0,
                reb_edge=db - ob if np.isfinite(ob) and np.isfinite(db) else 0.0)


def prepare(s, b, cell=True):
    """Completa lo stato con tutte le variabili dei modelli (mancanti, secondi, rimbalzo,
    abilita') e calcola tau e cluster. Restituisce (stato completo, info).
    cell=False salta il cluster (la mappa di R dell'app non ne ha bisogno)."""
    s = dict(s)
    if _given(s.get("tau")):                      # tau dato (la demo usa quello della catena)
        tau = int(s["tau"])
    else:
        tau = int(min(T, max(0, np.floor(s["shot_clock"]))))
    speed = s.get("handler_speed")
    s["handler_speed"] = b["speed_median"] if not _given(speed) else float(speed)
    mob = s.get("mate_open_best")
    s["mate_open_none"] = int(not _given(mob))
    s["mate_open_best"] = 0.0 if s["mate_open_none"] else float(mob)
    s["shot_clock_clean"] = float(s["shot_clock"])
    sec = int(s.get("sec_with_ball", 1)) if s["has_ball"] else 0
    s["sec_with_ball"] = min(MAX_SEC_BALL, sec)                    # propensione
    if not _given(s.get("touch_sec")):                              # modello del tiro
        s["touch_sec"] = max(sec - 1, 0)
    s.update(_rebound(s))
    p_zone, how, zone = _skill(s, b)
    s["shooter_p_zone"] = p_zone
    if not cell:
        return s, dict(tau=tau, shooter_p_zone=float(p_zone), skill_from=how, zone=zone)

    km = b["kmeans"]                              # cella: k-means con i pesi
    x = np.array([[s.get(c, np.nan) for c in km["features"]]], float)
    for j, c in enumerate(km["features"]):
        if np.isnan(x[0, j]):
            x[0, j] = b["cluster_fill"].get(c, 0.0)
    w = np.asarray(km.get("weights", np.ones(len(km["features"]))), float)
    z = km["scaler"].transform(pd.DataFrame(x, columns=km["features"])) * w
    cluster = int(km["kmeans"].predict(z)[0])
    available = bool(s["has_ball"] == 1 and s["frontcourt"] == 1 and s["dist_basket"] <= b["dist_max"])
    info = dict(tau=tau, cluster=cluster, C=float(b["C"][tau, cluster]), available=available,
                shooter_p_zone=round(float(p_zone), 3), skill_from=how, zone=zone,
                touch_sec=int(s["touch_sec"]))
    return s, info


def rarity(s, b):
    """Quanto e' insolita la situazione (s gia' completato da prepare): percentuale di momenti
    veri meno insoliti, livello ("ok", "unusual" >= 95%, "far" >= 99%) e variabili fuori
    dall'intervallo che contiene il 99% dei momenti veri. None se il pacchetto non ha il
    riferimento (build vecchio) o se nessuno ha la palla nella meta' campo d'attacco."""
    r = b.get("rarity")
    if r is None or not (s.get("has_ball") == 1 and s.get("frontcourt") == 1):
        return None
    x = np.array([float(s[f]) for f in r["features"]])
    d = float(r["nn"].kneighbors(((x - r["mean"]) / r["std"])[None, :])[0].mean())
    pct = float(np.searchsorted(r["cal"], d) / len(r["cal"]))
    out_of_range = [dict(feature=f, value=round(float(v), 2), lo=round(float(l), 2), hi=round(float(h), 2))
                    for f, v, l, h in zip(r["features"], x, r["lo"], r["hi"]) if v < l or v > h]
    level = "far" if pct >= 0.99 else ("unusual" if pct >= 0.95 else "ok")
    return dict(score=round(d, 3), pct=round(pct, 4), level=level, out_of_range=out_of_range)


def shot_value(probs, v, b):
    """R dalle probabilita' dei 5 esiti (stessa formula di shot_model.expected_points)."""
    ft, vo = b["ft"], b["v_oreb"]
    return float(probs[1] * vo + probs[2] * v + probs[3] * (v + ft) + probs[4] * v * ft)


def shot_probs(rows, b):
    """Probabilita' dei 5 esiti per una o piu' righe gia' complete (DataFrame)."""
    P = np.zeros((len(rows), len(CLASSES)))
    P[:, b["shot_model"].classes_] = b["shot_model"].predict_proba(rows[b["shot_features"]])
    P = np.clip(P, 1e-6, 1)
    return P / P.sum(axis=1, keepdims=True)


def decide(s, b):
    """Consiglio per uno stato (dizionario di features_from_positions o una riga di states.csv
    con shot_clock e sec_with_ball; facoltativi tau e touch_sec). Restituisce un dizionario
    con tutto il ragionamento."""
    s, out = prepare(s, b)
    out["rarity"] = rarity(s, b)
    out["dist_basket"] = float(s["dist_basket"])
    C = out["C"]
    if not out["available"]:
        out.update(R=np.nan, advice="tiro non disponibile",
                   why="senza palla, nella propria meta' campo o troppo lontano dal canestro")
        return out
    v = 3 if s["three_zone"] == 1 else 2
    P = shot_probs(pd.DataFrame([{f: s[f] for f in b["shot_features"]}]), b)[0]
    R = shot_value(P, v, b)
    prop = float(b["prop_model"].predict_proba(pd.DataFrame([{f: s[f] for f in b["prop_features"]}]))[0, 1])
    out.update(R=round(R, 3), value=v, prop=round(prop, 3),
               p={c: round(float(q), 3) for c, q in zip(CLASSES, P)},
               foul_points=round(float(P[3] * b["ft"] + P[4] * v * b["ft"]), 3), margin=round(R - C, 3))
    if prop < b["min_prop"]:
        out.update(advice="tiro inusuale: aspetta",
                   why=f"i giocatori tirano qui meno del {b['min_prop']:.0%} delle volte: R non e' verificabile")
    elif abs(R - C) < b["indiff"]:
        out.update(advice="indifferente",
                   why=f"|R - C| = {abs(R - C):.3f} < {b['indiff']:g}: entro il rumore del modello")
    elif R >= C:
        out.update(advice="tira", why=f"R = {R:.2f} supera la soglia C = {C:.2f}")
    else:
        out.update(advice="aspetta", why=f"R = {R:.2f} sotto la soglia C = {C:.2f}")
    return out


# --------------------------------------------------------------------------- demo
def _f(x, nd=2):
    return None if x is None or pd.isna(x) else round(float(x), nd)


# esito vero dell'azione con gli stessi nomi della simulazione (tool_sim.ENDS)
def _real_end(c):
    if c["outcome"] == "shot_made":
        return "and_one" if c.get("and_one") == 1 else "made"
    if c["outcome"] == "shot_missed":
        return "missed_oreb" if c.get("oreb") == 1 else "missed_dreb"
    if c["outcome"] == "foul":
        return "fouled" if c.get("foul_type") == "shooting" else "personal_foul"
    return "turnover"


def _real_outcome(r, chances, end_tau, b, names):
    """Come e' finita davvero l'azione da questo momento: esito, dopo quanti secondi, chi ha
    tirato e da dove, punti veri e punti contati come nella simulazione e in E6 (rimbalzo
    offensivo = V_oreb, fallo personale = V_pf del secondo in cui avviene)."""
    cid = r["chance_id"]          # testo come "0021500004_0000": NON convertire in numero
    if cid not in chances.index:
        return None
    c = chances.loc[cid]
    end = _real_end(c)
    pts = float(c["points"])
    y = pts
    if end == "missed_oreb":
        y = b["v_oreb"]
    elif end == "personal_foul":
        y = float(b["v_pf"][int(min(max(end_tau.get(cid, 0), 0), T))])
    sh = c.get("shooter_id")
    return dict(end=end, seconds_later=int(r["t_to_end"]), points=pts, y=round(y, 3),
                shooter=None if not _given(sh) else names.get(int(sh)),
                shot_value=None if not _given(c.get("shot_value")) or c["shot_value"] == 0 else int(c["shot_value"]),
                dist=_f(c.get("end_dist_basket"), 1), end_shot_clock=_f(c.get("end_shot_clock"), 1))


def _example(r, title, kind, res, names, real=None, keep_ball=False):
    """Uno stato vero in forma "da app": posizioni, cronometro, giocatori, esito vero."""
    def pid(c):
        v = r.get(c)
        return None if not _given(v) else int(v)
    att = [dict(x=_f(r[f"off{i}_x"]), y=_f(r[f"off{i}_y"]), id=pid(f"off{i}_id"),
                name=names.get(pid(f"off{i}_id"))) for i in range(1, 6)]
    de = [dict(x=_f(r[f"def{i}_x"]), y=_f(r[f"def{i}_y"]), id=pid(f"def{i}_id"),
               name=names.get(pid(f"def{i}_id"))) for i in range(1, 6)]
    model = {k: v for k, v in res.items() if k in ("R", "C", "prop", "advice", "cluster", "tau", "p",
                                                   "foul_points", "margin")}
    ball = dict(x=_f(r["ball_x"]), y=_f(r["ball_y"]), z=_f(r.get("ball_z"), 1))
    if r["shot_taken"] == 1 and r["has_ball"] != 1 and not keep_ball:
        # istante del tiro con la palla gia' partita: nella catena il tiro e' disponibile per
        # definizione; nell'app la palla va in mano al tiratore, altrimenti "non disponibile"
        ball = dict(x=_f(r["off1_x"] + 0.5), y=_f(r["off1_y"]), z=4.5)
    return dict(
        title=title, kind=kind, chance_id=str(r["chance_id"]), game_id=str(r.get("game_id", "")),
        t_to_end=int(r["t_to_end"]),
        ball=ball,
        attackers=att, defenders=de, handler=0,
        shot_clock=_f(r["shot_clock_clean"], 1), tau=int(r["tau"]),
        handler_speed=_f(r["handler_speed"], 1), touch_sec=int(r["touch_sec"]),
        player_took_shot=bool(r["shot_taken"] == 1), chance_outcome=str(r.get("outcome_end", "")),
        chance_points=_f(r.get("points_end"), 0), model=model, real=real)


POS_CHECK = ["has_ball", "frontcourt", "dist_basket", "angle", "three_zone", "def_dist1", "def_dist2",
             "n_def_closer_to_basket", "mate_open_best", "mate_open_mean"]


def from_row_positions(r):
    """Lo stato ricostruito SOLO dalle posizioni grezze di una riga di states.csv, come fa
    l'app (off1 = giocatore con la palla, gli altri in ordine)."""
    att = [(r[f"off{i}_x"], r[f"off{i}_y"]) for i in range(1, 6)]
    de = [(r[f"def{i}_x"], r[f"def{i}_y"]) for i in range(1, 6)]
    z = r.get("ball_z")
    ball = (r["ball_x"], r["ball_y"], 4.0 if not _given(z) else z)
    return features_from_positions(ball, att, de, r["shot_clock_clean"], handler_speed=r["handler_speed"],
                                   sec_with_ball=int(r["touch_sec"]) + 1, handler=0,
                                   player_id=r["handler_id"])


def check_positions(smp, b):
    """L'app ricalcola le variabili dalle posizioni: devono coincidere con quelle del dataset."""
    print("\n=== Controllo: variabili ricalcolate dalle posizioni (come nell'app) ===")
    ok = smp.dropna(subset=[f"off{i}_x" for i in range(1, 6)] + [f"def{i}_x" for i in range(1, 6)])
    rec = [from_row_positions(r) for _, r in ok.iterrows()]
    for c in POS_CHECK:
        a = np.array([s[c] for s in rec], float)
        d0 = ok[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(d0)
        same = both_nan | (np.abs(a - d0) < 0.01)
        print(f"   {c:<24} uguale nel {same.mean():6.1%} degli stati")
        if c == "has_ball":
            shot = ok["shot_taken"].to_numpy() == 1
            print(f"   {'':<24} (diversi: {(~same & shot).sum()} su {(~same).sum()} sono istanti di tiro con la "
                  f"palla gia' partita: nella catena il tiro li' e' disponibile per definizione)")
    term = ok["t_to_end"].to_numpy() == 0
    tz = np.array([s["three_zone"] for s in rec]) != ok["three_zone"].to_numpy()
    print(f"   (three_zone diverso: {tz[term].sum()} su {term.sum()} istanti di tiro, dove il dataset usa il "
          f"valore ufficiale; {tz[~term].sum()} negli altri stati)")
    R_pos, same_adv = [], []
    for s, (_, r) in zip(rec, ok.iterrows()):
        s["tau"] = r["tau"]
        o = decide(s, b)
        R_pos.append(o["R"])
        same_adv.append(o["advice"] == r["res"]["advice"])
    R_pos = np.array(R_pos, float)
    m = ~np.isnan(R_pos) & ~np.isnan(ok["R_t"].to_numpy(float))
    print(f"   R dalle posizioni contro R dalle variabili del dataset: differenza assoluta media "
          f"{np.mean(np.abs(R_pos[m] - ok['R_t'].to_numpy(float)[m])):.4f}; stesso consiglio nel "
          f"{np.mean(same_adv):.1%} degli stati")


def cluster_medoids(d_all, b):
    """Per ogni cluster il momento vero piu' vicino al suo centro (medoide), con le stesse variabili,
    la stessa standardizzazione e gli stessi pesi del k-means; il cluster e' quello della catena.
    Solo momenti con le posizioni di tutti e 10 i giocatori e della palla."""
    km = b["kmeans"]
    feats = list(km["features"])
    X = d_all.copy()
    X["mate_open_none"] = X["mate_open_best"].isna().astype(int)
    X["mate_open_best"] = X["mate_open_best"].fillna(0.0)
    for c in feats:
        X[c] = X[c].fillna(b["cluster_fill"].get(c, 0.0))
    w = np.asarray(km.get("weights", np.ones(len(feats))), float)
    z = km["scaler"].transform(X[feats]) * w
    centers = km["kmeans"].cluster_centers_
    dist = np.linalg.norm(z - centers[d_all["cluster"].to_numpy()], axis=1)
    pos = [f"{p}{i}_{a}" for p in ("off", "def") for i in range(1, 6) for a in "xy"] + ["ball_x", "ball_y"]
    ok = d_all[pos].notna().all(axis=1).to_numpy()
    out = []
    for c in CLUSTER_ORDER:
        m = (d_all["cluster"].to_numpy() == c) & ok
        if not m.any():
            continue
        i = np.flatnonzero(m)[np.argmin(dist[m])]
        r = d_all.iloc[i].copy()
        r["medoid_dist"], r["median_dist"] = dist[i], float(np.median(dist[m]))
        out.append(r)
    return pd.DataFrame(out)


def demo(n_check=2000, seed=0):
    from shot_model import load_states
    from shot_propensity import seconds_with_ball
    b = load_bundle()
    print(f"Caricato {BUNDLE}: {b['info']['n_shots']:,} tiri, FT% {b['ft']:.3f}, V_oreb {b['v_oreb']:.3f}, "
          f"soglie {b['C'].shape}, banda di indifferenza {b['indiff']:g}")
    st = load_states()                                   # con touch_sec (touch_time.csv)
    st["sec_with_ball"] = seconds_with_ball(st)
    # come finisce l'azione (stato finale): per raccontare gli esempi
    end = st[st["t_to_end"] == 0][["chance_id", "outcome", "points"]].rename(
        columns={"outcome": "outcome_end", "points": "points_end"})
    mdp = pd.read_csv(P3 / f"mdp_states_k{K}.csv",
                      usecols=["chance_id", "t_to_end", "tau", "cluster", "R_rf", "shot_available", "shot_taken"])
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", "p_shot_rf"])
    d = mdp.merge(pr, on=["chance_id", "t_to_end"], how="left").merge(
        st, on=["chance_id", "t_to_end"], how="left", suffixes=("", "_st")).merge(
        end, on="chance_id", how="left")
    d_all = d.copy()                                     # tutti gli stati di decisione (per i medoidi)
    d = d[d["shot_available"] == 1].reset_index(drop=True)
    d["shot_clock"] = d["shot_clock_clean"]
    names = b["players"].set_index("player_id")["name"].to_dict()
    chances = pd.read_csv(DATA / "chances.csv").set_index("chance_id")
    end_tau = pd.read_csv(P3 / f"mdp_states_k{K}.csv", usecols=["chance_id", "tau"]).groupby("chance_id")["tau"].min()
    end_tau = end_tau.to_dict()

    def run(row):
        s = row.to_dict()
        s["player_id"] = row["handler_id"]
        return decide(s, b)                      # tau e touch_sec veri sono nella riga

    print("\n=== Controllo su stati veri a caso (strumento contro catena) ===")
    smp = d.sample(min(n_check, len(d)), random_state=seed)
    res = [run(r) for _, r in smp.iterrows()]
    same_cl = np.mean([r["cluster"] == c for r, c in zip(res, smp["cluster"])])
    Rt = np.array([r["R"] for r in res], float)
    print(f"stati: {len(smp):,}; stesso cluster della catena: {same_cl:.1%} (deve essere ~100%)")
    print(f"tiro disponibile anche per lo strumento: {np.mean(~np.isnan(Rt)):.1%} (deve essere ~100%)")
    ok = ~np.isnan(Rt) & smp["R_rf"].notna().to_numpy()
    print(f"R strumento contro R della catena (fuori campione): correlazione "
          f"{np.corrcoef(Rt[ok], smp['R_rf'].to_numpy()[ok])[0, 1]:.3f}, differenza media "
          f"{np.mean(Rt[ok] - smp['R_rf'].to_numpy()[ok]):+.3f} (lo strumento usa tutte le partite)")
    tk = ok & (smp["shot_taken"].to_numpy() == 1)
    if tk.any():
        print(f"   solo sui tiri presi davvero ({tk.sum()}): differenza media "
              f"{np.mean(Rt[tk] - smp['R_rf'].to_numpy()[tk]):+.3f} (questi tiri la foresta li ha visti: "
              f"una differenza grande vorrebbe dire che li ha imparati a memoria)")
    pt = np.array([r.get("prop", np.nan) for r in res], float)
    okp = ~np.isnan(pt) & smp["p_shot_rf"].notna().to_numpy()
    if okp.any():
        print(f"propensione strumento contro catena: correlazione "
              f"{np.corrcoef(pt[okp], smp['p_shot_rf'].to_numpy()[okp])[0, 1]:.3f}")
    adv = pd.Series([r["advice"] for r in res]).value_counts(normalize=True)
    print("consigli: " + ", ".join(f"{k} {v:.1%}" for k, v in adv.items()))

    smp = smp.assign(R_t=Rt, margin=[r.get("margin", np.nan) for r in res],
                     prop_t=pt, res=res,
                     pfoul=[(r["p"]["and_one"] + r["p"]["fouled"]) if "p" in r else np.nan for r in res],
                     advice=[r["advice"] for r in res])
    check_positions(smp, b)
    # Esempi: niente ultimi 2 secondi (li' C ~ 0 e tirare vince sempre: veri ma banali);
    # fallo cercato: prima i tiri presi davvero (il giocatore tira aspettandosi il fallo).
    mid = smp[smp["tau"] >= 3]
    foul = mid[(mid["def_dist1"] < 2) & (mid["advice"] == "tira")].sort_values(
        ["shot_taken", "pfoul"], ascending=False)
    picks = [
        ("Tiro netto", "clear_shot", mid[mid["advice"] == "tira"].nlargest(2, "margin")),
        ("Attesa netta", "clear_wait", mid[mid["advice"] == "aspetta"].nsmallest(2, "margin")),
        ("Decisione al limite", "borderline", mid[mid["advice"] == "indifferente"]
         .assign(a=lambda x: x["margin"].abs()).nsmallest(3, "a")),
        ("Fallo cercato (difensore addosso, alta probabilita' di fallo)", "foul_seeking", foul.head(3)),
        ("Tiro inusuale (propensione < 5%)", "unusual",
         mid[mid["advice"].str.startswith("tiro inusuale") & (mid["def_dist1"] >= 2)].nlargest(2, "R_t")),
    ]
    print("\n=== Esempi ===")
    examples = []
    for title, kind, rows in picks:
        if not len(rows):
            print(f"\n(nessun esempio per: {title}; aumentare --n-check)")
        for _, r in rows.iterrows():
            o = r["res"]
            took = "ha tirato" if r["shot_taken"] == 1 else "non ha tirato"
            print(f"\n-- {title} (azione {r['chance_id']}, {int(r['tau'])} s sul cronometro; il giocatore {took}; "
                  f"l'azione finisce: {r['outcome_end']}, {r['points_end']:.0f} punti)")
            print(f"   distanza {r['dist_basket']:.1f} ft{' (da 3)' if r['three_zone'] == 1 else ''}, "
                  f"difensore a {r['def_dist1']:.1f} ft, compagno piu' libero a "
                  f"{r['mate_open_best'] if pd.notna(r['mate_open_best']) else float('nan'):.1f} ft, "
                  f"palla da {int(r['touch_sec']) + 1} s, portatore {names.get(int(r['handler_id']), '?')}, "
                  f"abilita' nella zona {o['shooter_p_zone']:.3f} ({o['skill_from']})")
            if "p" in o:
                pp = o["p"]
                print(f"   esiti: canestro {pp['made']:.2f}, canestro+fallo {pp['and_one']:.2f}, fallo {pp['fouled']:.2f}, "
                      f"errore con rimb. off. {pp['missed_oreb']:.2f}; punti dai falli {o['foul_points']:.2f}")
                print(f"   R = {o['R']:.3f} (catena, fuori campione: {r['R_rf']:.3f}), C = {o['C']:.3f} "
                      f"(cluster {o['cluster']}), propensione {o['prop']:.3f}")
            if o.get("rarity"):
                print(f"   situazione piu' insolita del {o['rarity']['pct']:.0%} dei momenti veri ({o['rarity']['level']})")
            print(f"   -> {o['advice'].upper()}: {o['why']}")
            examples.append(_example(r, title, kind, o, names, _real_outcome(r, chances, end_tau, b, names)))

    print("\n=== Un esempio tipico per ogni cluster (il momento vero piu' vicino al centro) ===")
    d_all["shot_clock"] = d_all["shot_clock_clean"]
    for _, r in cluster_medoids(d_all, b).iterrows():
        o = run(r)
        # palla dov'era davvero (anche se e' l'istante di un tiro): l'esempio mostra il tipo di situazione
        ex = _example(r, f"Cluster {int(r['cluster'])}", "cluster", o, names, _real_outcome(r, chances, end_tau, b, names),
                      keep_ball=True)
        ex["cluster"] = int(r["cluster"])
        ex["medoid_dist"] = round(float(r["medoid_dist"]), 3)
        examples.append(ex)
        print(f"  cluster {int(r['cluster']):>2}: azione {r['chance_id']}, {int(r['tau']):>2} s, palla a x {r['ball_x']:5.1f} "
              f"y {r['ball_y']:4.1f}, portatore {names.get(int(r['handler_id']), '?') if _given(r['handler_id']) else '?'}, "
              f"distanza dal centro {r['medoid_dist']:.3f} (mediana del cluster {r['median_dist']:.3f}); "
              f"consiglio dello strumento: {o['advice']}")

    rnd = d.sample(min(N_RANDOM_EXAMPLES, len(d)), random_state=seed + 1)
    for _, r in rnd.iterrows():
        examples.append(_example(r, "Situazione vera a caso", "random", {}, names,
                                 _real_outcome(r, chances, end_tau, b, names)))
    OUT.mkdir(parents=True, exist_ok=True)
    EXAMPLES.write_text(json.dumps(examples, ensure_ascii=False, indent=0, default=str), encoding="utf-8")
    found = sum(1 for x in examples if x.get("real"))
    print(f"\nScritto {EXAMPLES}: {len(examples) - len(rnd)} esempi scelti (tra cui {sum(x['kind'] == 'cluster' for x in examples)} "
          f"tipi di situazione) + {len(rnd)} situazioni a caso; "
          f"con l'esito vero dell'azione: {found} su {len(examples)} (devono essere tutti)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "demo"])
    ap.add_argument("--n-check", type=int, default=2000, help="stati veri usati dalla demo")
    args = ap.parse_args()
    build() if args.cmd == "build" else demo(args.n_check)


if __name__ == "__main__":
    main()
