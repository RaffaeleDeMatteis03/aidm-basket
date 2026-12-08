"""Blocco C: lo strumento interattivo (app locale nel browser).

Uso (dalla cartella aidm-basket, con l'ambiente attivato; serve una volta "pip install flask"):
    python src/tool_app.py
Si apre da solo il browser su http://127.0.0.1:5000 (se no, aprire l'indirizzo a mano).
Per chiudere: Ctrl+C nel Prompt dei comandi.

Come funziona
-------------
La pagina (src/tool_app.html) disegna il mezzo campo d'attacco con 5 attaccanti, 5 difensori
e la palla, che si spostano col mouse. A ogni modifica la pagina manda le posizioni, il
cronometro e i giocatori a questo programma, che chiama decide() di tool_model.py (il
"cervello": modello del tiro, propensione, cluster e soglie della politica ottima) e
rimanda R, C, le probabilita' degli esiti, la propensione e il consiglio. Tutto resta sul
portatile: il modello e' quello salvato da "python src/tool_model.py build".

Richieste che la pagina fa al programma (JSON):
    GET  /api/init      giocatori della stagione, esempi (examples.json), descrizioni dei cluster
    POST /api/decide    uno stato -> consiglio
    POST /api/map       mappa di R: valore del tiro se il portatore fosse in ogni punto del campo
    POST /api/simulate  l'azione giocata 2.000 volte: "se tira adesso" e "se aspetta" (tool_sim.py;
                        serve results/tool/sim_cells.joblib, da "python src/tool_sim.py build")
"""
import json
import math
import os
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)                        # i percorsi di tool_model.py sono relativi a aidm-basket

from flask import Flask, jsonify, request, send_file  # noqa: E402

import tool_model as tm  # noqa: E402
import tool_sim as ts  # noqa: E402

PAGE = ROOT / "src" / "tool_app.html"
HOST, PORT = "127.0.0.1", 5000
MAP_STEP = 1.5                        # ft: passo della griglia della mappa di R
MAP_X = (1.0, 46.0)                   # meta' campo d'attacco (il canestro e' a x = 5,25)
MAP_Y = (1.0, 49.0)

# Descrizioni a parole dei 12 cluster (k-means k = 12, configurazione "D" del blocco B:
# medie in results/phase3/clusters_k12.csv). Valgono per QUESTO file kmeans_k12.joblib:
# se si rifa il k-means i numeri dei cluster cambiano e queste righe vanno riscritte.
CLUSTER_LABELS = {          # come nelle figure del report (cluster_gallery.py) e in E4
    5: "close to the basket",
    7: "inside the arc, packed defence",
    6: "pass in the air near the basket",
    11: "wing at the three-point line",
    2: "wing at the three-point line (other side)",
    8: "ball-handler setting up the play",
    9: "pass in the air around the arc",
    0: "fast transition over half court",
    10: "bringing the ball up, team-mates ahead",
    1: "bringing the ball up, everyone back",
    3: "deep in the back court, defender close",
    4: "deep in the back court, defence retreated",
}
ADVICE_EN = {
    "tira": "SHOOT",
    "aspetta": "WAIT",
    "indifferente": "TOSS-UP",
    "tiro inusuale: aspetta": "UNUSUAL SHOT: WAIT",
    "tiro non disponibile": "NO SHOT",
}

app = Flask(__name__)
print("Carico il modello (results/tool/tool_model.joblib)...")
B = tm.load_bundle()
EXAMPLES = json.loads(tm.EXAMPLES.read_text(encoding="utf-8")) if tm.EXAMPLES.exists() else []
SIMDATA = ts.load_sim()


def load_online():
    """Giocatori di stagioni recenti scaricati con tool_online.py (results/tool/players_*.csv).
    Chiave "stagione:id": gli id NBA sono gli stessi in tutte le stagioni, e il LeBron di oggi
    non deve prendere le percentuali del 2015-16. Al modello passano come percentuali date."""
    out = []
    for f in sorted(tm.OUT.glob("players_*.csv")):
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Non riesco a leggere {f}: {e}")
            continue
        for r in df.itertuples():
            out.append(dict(id=f"{r.season}:{int(r.player_id)}", name=str(r.name), teams=str(r.teams),
                            season=str(r.season), online=True, p3=float(r.p_3), p_rim=float(r.p_rim),
                            p_mid=float(r.p_mid), att3=int(r.att3), attrim=int(r.attrim), attmid=int(r.attmid)))
    return out


ONLINE = load_online()
print(f"Pronto: {len(B['players'])} giocatori, {len(EXAMPLES)} esempi, simulazione "
      f"{'disponibile' if SIMDATA else 'NON disponibile (manca results/tool/sim_cells.joblib)'}; "
      f"giocatori scaricati da internet: {len(ONLINE)}.")


def clean(x):
    """Per il JSON: NaN -> null, tipi numpy -> tipi Python."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def player_kwargs(p):
    """Abilita' del portatore: {"id": ...} giocatore della stagione, {"p3", "p_rim", "p_mid"}
    percentuali proprie (da 0 a 1), altrimenti media della lega."""
    if not p:
        return {}
    if p.get("id") is not None:
        return {"player_id": int(p["id"])}
    out = {}
    for k in ("p3", "p_rim", "p_mid"):
        if p.get(k) is not None:
            out[k] = float(p[k])
    return out


def state_from_request(d, handler_pos=None):
    """Dallo stato della pagina alle variabili del modello. handler_pos sposta il portatore
    (e la palla con lui): serve alla mappa di R."""
    att = [(float(a["x"]), float(a["y"])) for a in d["attackers"]]
    de = [(float(a["x"]), float(a["y"])) for a in d["defenders"]]
    ball = d["ball"]
    ball = (float(ball["x"]), float(ball["y"]), float(ball.get("z") or 4.5))
    h = d.get("handler")
    if h is None:                                   # il piu' vicino alla palla
        h = int(np.argmin([math.hypot(x - ball[0], y - ball[1]) for x, y in att]))
    h = int(h)
    if handler_pos is not None:
        att[h] = handler_pos
        ball = (handler_pos[0] + 0.5, handler_pos[1], 4.5)
    held = d.get("held_sec")
    speed = d.get("handler_speed")
    s = tm.features_from_positions(
        ball, att, de, float(d["shot_clock"]), handler_speed=None if speed is None else float(speed),
        sec_with_ball=int(held or 0) + 1, handler=h,
        **player_kwargs(d["attackers"][h].get("player")))
    if d.get("tau") is not None:          # esempio vero: il secondo della catena (tau ancorato)
        s["tau"] = int(d["tau"])
    return s, h


RARITY_NAMES = {
    "dist_basket": "distance from the basket", "angle": "angle to the basket",
    "def_dist1": "nearest defender", "def_dist2": "second-nearest defender",
    "n_def_closer_to_basket": "defenders closer to the basket than him", "handler_speed": "speed",
    "mate_open_best": "most open team-mate (defender distance)", "mate_open_none": "no team-mate within 28 ft",
    "mate_open_mean": "team-mates' average defender distance",
    "n_off_near_rim": "team-mates within 10 ft of the rim", "n_def_near_rim": "defenders within 10 ft of the rim",
    "off_best_dist_rim": "closest team-mate to the rim", "reb_edge": "rebound edge (defender minus team-mate)",
}


def english_why(o, b, s, ball_gap):
    """Spiegazione in inglese; per "tiro non disponibile" dice la causa vera."""
    a = o["advice"]
    if a == "tiro non disponibile":
        if not s["has_ball"]:
            return (f"No shot: nobody holds the ball (the nearest attacker is {ball_gap:.1f} ft from it). "
                    "Click an attacker to give him the ball.")
        if not s["frontcourt"]:
            return "No shot: the ball is in the back court."
        return (f"No shot: he is {s['dist_basket']:.1f} ft from the basket, beyond {b['dist_max']:.1f} ft "
                "(only 1 real shot in 200 is taken from further away, too few to estimate its value).")
    if a.startswith("tiro inusuale"):
        return (f"Players shoot in situations like this less than {b['min_prop']:.0%} of the time "
                f"(propensity {o['prop']:.1%}): the model has too few such shots to trust R, so it waits.")
    if a == "indifferente":
        return (f"|R - C| = {abs(o['R'] - o['C']):.3f} < {b['indiff']:g}: the difference is within the "
                "noise of the forest (a different random seed moves R by about 0.05).")
    if a == "tira":
        return f"Shooting now ({o['R']:.2f}) is worth more than waiting ({o['C']:.2f})."
    return f"Waiting ({o['C']:.2f}) is worth more than shooting now ({o['R']:.2f})."


@app.get("/")
def page():
    return send_file(PAGE)


@app.get("/api/init")
def init():
    pl = B["players"]
    players = [dict(id=int(r.player_id), name=str(r.name), teams=str(r.teams), season="2015-16",
                    p3=float(r.p_3), p_rim=float(r.p_rim), p_mid=float(r.p_mid),
                    att3=int(r.att3), attrim=int(r.attrim), attmid=int(r.attmid))
               for r in pl.itertuples()] + ONLINE
    prior = B["skill_prior"]
    return jsonify(clean(dict(
        players=players, examples=EXAMPLES,
        league=dict(p3=prior["p3_league"], p_rim=prior["prim_league"], p_mid=prior["pmid_league"]),
        clusters={int(k): v for k, v in CLUSTER_LABELS.items()},
        dist_max=B["dist_max"], indiff=B["indiff"], min_prop=B["min_prop"],
        speed_median=B["speed_median"], basket=list(tm.BASKET),
        info=B["info"], ft=B["ft"], v_oreb=B["v_oreb"], can_simulate=SIMDATA is not None)))


@app.post("/api/decide")
def api_decide():
    d = request.get_json()
    s, h = state_from_request(d)
    o = tm.decide(s, B)
    o["handler"] = h
    src = (d["attackers"][h].get("player") or {}).get("source")
    if src:                                   # giocatore scaricato: percentuali della sua stagione
        o["skill_from"] = src
    o["advice_en"] = ADVICE_EN.get(o["advice"], o["advice"])
    att = d["attackers"][h]
    gap = math.hypot(float(att["x"]) - float(d["ball"]["x"]), float(att["y"]) - float(d["ball"]["y"]))
    o["why_en"] = english_why(o, B, s, gap)
    if o.get("rarity"):
        for r in o["rarity"]["out_of_range"]:
            r["name"] = RARITY_NAMES.get(r["feature"], r["feature"])
            r["unit"] = {"handler_speed": " ft/s", "angle": " deg"}.get(
                r["feature"], "" if r["feature"].startswith(("n_", "mate_open_none")) else " ft")
    o["cluster_label"] = CLUSTER_LABELS.get(o["cluster"], f"cluster {o['cluster']}")
    o["C_curve"] = [float(B["C"][t, o["cluster"]]) for t in range(B["C"].shape[0])]
    o["features"] = {k: s.get(k) for k in ("has_ball", "frontcourt", "dist_basket", "three_zone",
                                           "def_dist1", "def_dist2", "mate_open_best",
                                           "n_def_closer_to_basket", "handler_speed")}
    return jsonify(clean(o))


@app.post("/api/map")
def api_map():
    """R in ogni punto del mezzo campo: il portatore (con la palla) spostato li', tutti gli
    altri fermi. Punti fuori dalla distanza massima di tiro: null."""
    d = request.get_json()
    xs = np.arange(MAP_X[0], MAP_X[1] + 1e-9, MAP_STEP)
    ys = np.arange(MAP_Y[0], MAP_Y[1] + 1e-9, MAP_STEP)
    rows, where, vals = [], [], []
    for y in ys:
        for x in xs:
            s, _ = state_from_request(d, handler_pos=(float(x), float(y)))
            if s["dist_basket"] > B["dist_max"]:
                continue
            full, _ = tm.prepare(s, B, cell=False)
            rows.append({f: full[f] for f in B["shot_features"]})
            vals.append(3 if full["three_zone"] == 1 else 2)
            where.append((float(x), float(y)))
    out = []
    if rows:
        P = tm.shot_probs(pd.DataFrame(rows), B)
        for (x, y), p, v in zip(where, P, vals):
            out.append([x, y, round(tm.shot_value(p, v, B), 3)])
    return jsonify(dict(step=MAP_STEP, points=out))


@app.post("/api/simulate")
def api_simulate():
    """L'azione giocata molte volte, nelle due versioni (tool_sim.simulate)."""
    if SIMDATA is None:
        return jsonify(dict(error="Run 'python src/tool_sim.py build' first."))
    d = request.get_json()
    s, _ = state_from_request(d)
    o = tm.decide(s, B)
    out = ts.simulate(o, B, SIMDATA, n=ts.N_SIM, seed=int(d.get("seed", 0)))
    out["labels"] = {int(k): v for k, v in CLUSTER_LABELS.items()}
    out["end_names"] = ts.END_EN
    out["no_shot_names"] = ts.NO_SHOT_EN
    return jsonify(clean(out))


def already_running():
    """Vero se qualcosa usa gia' la porta (di solito l'app aperta in un'altra finestra)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((HOST, PORT))
        return False
    except OSError:
        return True
    finally:
        s.close()


def main():
    if not PAGE.exists():
        sys.exit(f"Manca {PAGE}")
    url = f"http://{HOST}:{PORT}"
    if already_running():
        print(f"L'app e' gia' aperta (porta {PORT} occupata): apro solo il browser su {url}.")
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        return
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"Apri {url} nel browser. Per chiudere: Ctrl+C.")
    app.run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
