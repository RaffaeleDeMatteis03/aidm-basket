"""Fase 3: induzione all'indietro per il problema "tira o aspetta".

La funzione backward_induction() e' generica: la usano sia i test qui sotto
(esperimento E1, casi risolvibili a mano) sia l'MDP vero (solve_mdp.py).

Uso (dalla cartella aidm-basket, ambiente attivo):
    python src/bellman.py > fase3_bellman_test.txt

Notazione
---------
tau = secondi interi rimasti sul cronometro dei 24, da 0 a T.
c   = cluster (situazione in campo), da 0 a k-1.
Stati assorbenti (palla persa, fallo personale, ...): m colonne in coda a P.

    C_tau(c) = sum_c' P_tau(c'|c) V_{tau-1}(c') + sum_a P_tau(a|c) valore(a)
    V_tau(c) = media sugli stati s di (c, tau) di max{ R(s), C_tau(c) }
    C_0(c)   = 0  (a tau = 0 non si puo' aspettare: violazione dei 24)

R(s) = NaN significa tiro non disponibile: lo stato puo' solo aspettare.

La stessa ricorsione serve anche a VALUTARE una politica data (osservata, miope, ...):
al posto del max si usa la scelta imposta dalla politica (evaluate_policy).
"""
import numpy as np


def _absorb_table(absorb_values, T):
    """Valori degli stati assorbenti come tabella (T+1, m): costanti o dipendenti da tau."""
    a = np.asarray(absorb_values, dtype=float)
    if a.ndim == 1:
        a = np.tile(a, (T + 1, 1))
    if a.shape[0] != T + 1:
        raise ValueError(f"absorb_values: attese {T + 1} righe (una per tau), trovate {a.shape[0]}")
    return a


def cell_value(R, C, shoot=None):
    """Valore di una cella e quota di stati che tirano, dato il valore di aspettare C.

    shoot = None: politica ottima, si tira dove R(s) >= C.
    shoot = array di vero/falso: politica data (per esempio quella osservata).
    """
    R = np.asarray(R, dtype=float)
    if R.size == 0:                      # cella senza stati osservati
        return C, np.nan
    if shoot is None:
        shoot = R >= C                   # NaN >= C e' False: si aspetta
    else:
        shoot = np.asarray(shoot, dtype=bool)
        if shoot.shape != R.shape:
            raise ValueError("shoot e R devono avere la stessa lunghezza")
        if np.isnan(R[shoot]).any():
            raise ValueError("la politica tira in uno stato senza tiro disponibile")
    return float(np.where(shoot, R, C).mean()), float(shoot.mean())


def backward_induction(R_by_cell, P, absorb_values, T=24, shoot_by_cell=None):
    """
    R_by_cell     : dict {(tau, c): array dei R(s) degli stati osservati in quella cella}
    P             : array (T+1, k, k+m); P[tau, c] = probabilita' di arrivo a tau-1.
                    Le prime k colonne sono i cluster, le ultime m gli assorbenti.
                    P[0] non viene usata.
    absorb_values : valore di ogni stato assorbente: array (m,) se costante,
                    oppure (T+1, m) se dipende da tau. La riga tau si usa per gli
                    assorbimenti che avvengono partendo da tau.
    shoot_by_cell : None = politica ottima (max tra tirare e aspettare).
                    Altrimenti dict {(tau, c): array di vero/falso allineato a R_by_cell}
                    = politica data, che viene solo valutata.
    Ritorna V, C, share: array (T+1, k). share = quota di stati che tirano.
    """
    P = np.asarray(P, dtype=float)
    A = _absorb_table(absorb_values, T)
    k = P.shape[1]
    V = np.zeros((T + 1, k))
    C = np.zeros((T + 1, k))
    share = np.full((T + 1, k), np.nan)
    for tau in range(T + 1):
        for c in range(k):
            if tau > 0:
                row = P[tau, c]
                C[tau, c] = row[:k] @ V[tau - 1] + row[k:] @ A[tau]
            shoot = None if shoot_by_cell is None else shoot_by_cell.get((tau, c), [])
            V[tau, c], share[tau, c] = cell_value(R_by_cell.get((tau, c), []), C[tau, c], shoot)
    return V, C, share


def evaluate_policy(R_by_cell, shoot_by_cell, P, absorb_values, T=24):
    """Valore di una politica data: stessa ricorsione, con la regola imposta al posto del max."""
    return backward_induction(R_by_cell, P, absorb_values, T, shoot_by_cell)


def state_values(R, tau, c, C, shoot=None):
    """Valore di singoli stati (per esempio il primo stato di ogni azione).

    R, tau, c : array della stessa lunghezza; C : tabella (T+1, k) di backward_induction.
    shoot = None: politica ottima; altrimenti array di vero/falso.
    La media sui primi stati delle azioni e' il valore atteso per possesso.
    """
    R = np.asarray(R, dtype=float)
    Cs = C[np.asarray(tau, dtype=int), np.asarray(c, dtype=int)]
    if shoot is None:
        shoot = R >= Cs
    return np.where(np.asarray(shoot, dtype=bool), R, Cs)


# ---------------------------------------------------------------------------
# Test (esperimento E1)
# ---------------------------------------------------------------------------
def stay_matrix(T, p_stay=1.0):
    """Un solo cluster; con prob. 1 - p_stay si perde palla (assorbente di valore 0)."""
    P = np.zeros((T + 1, 1, 2))
    P[:, 0, 0] = p_stay
    P[:, 0, 1] = 1.0 - p_stay
    return P


def test_two_values():
    """Esempio della chat: tiro da 1,2 con prob. 0,3 oppure da 0,8 con prob. 0,7."""
    T = 3
    R = np.array([1.2] * 3 + [0.8] * 7)
    V, C, share = backward_induction({(t, 0): R for t in range(T + 1)},
                                     stay_matrix(T), [0.0], T)
    expected = [0.92, 1.004, 1.0628, 1.10396]
    assert np.allclose(V[:, 0], expected), V[:, 0]
    assert np.allclose(share[:, 0], [1.0, 0.3, 0.3, 0.3])
    print("test_two_values passed:", np.round(V[:, 0], 4))


def uniform_grid(b, n=200_000):
    return (np.arange(n) + 0.5) / n * b


def test_uniform(b=3.0, T=24, p_stay=1.0, tol=1e-4):
    """Tiri di qualita' uniforme su [0, b], uno nuovo ogni secondo.
    Soluzione esatta: V_0 = b/2,  V_tau = (b^2 + (p V_{tau-1})^2) / (2b)."""
    R = uniform_grid(b)
    V, C, _ = backward_induction({(t, 0): R for t in range(T + 1)},
                                 stay_matrix(T, p_stay), [0.0], T)
    exact = np.zeros(T + 1)
    exact[0] = b / 2
    for t in range(1, T + 1):
        exact[t] = (b ** 2 + (p_stay * exact[t - 1]) ** 2) / (2 * b)
    err = np.abs(V[:, 0] - exact).max()
    assert err < tol, err
    print(f"test_uniform (b={b}, p_stay={p_stay}) passed: errore massimo {err:.1e}")
    return V[:, 0], C[:, 0], exact


def test_two_clusters():
    """Cluster 0 (tiro da 0,5) passa al cluster 1 (tiro da 1,5) con prob. 0,5.
    Soluzione esatta: V_tau(0) = 1,5 - 0,5^tau, V_tau(1) = 1,5."""
    T = 10
    P = np.zeros((T + 1, 2, 2))
    P[:, 0, 0] = P[:, 0, 1] = 0.5
    P[:, 1, 1] = 1.0
    R = {}
    for t in range(T + 1):
        R[(t, 0)] = np.array([0.5])
        R[(t, 1)] = np.array([1.5])
    V, C, _ = backward_induction(R, P, np.zeros(0), T)
    taus = np.arange(T + 1)
    assert np.allclose(V[:, 0], 1.5 - 0.5 ** taus), V[:, 0]
    assert np.allclose(V[:, 1], 1.5)
    print("test_two_clusters passed")


def test_unavailable_and_empty():
    """Tiro non disponibile (NaN) e celle vuote: valgono quanto aspettare."""
    P = stay_matrix(2)
    R = {(0, 0): np.array([1.0]), (1, 0): np.array([np.nan, np.nan])}   # (2, 0) vuota
    V, C, share = backward_induction(R, P, [0.0], 2)
    assert np.allclose(V[:, 0], [1.0, 1.0, 1.0]) and share[1, 0] == 0.0
    assert np.isnan(share[2, 0])
    print("test_unavailable_and_empty passed")


def test_policy_evaluation():
    """Valutare la politica ottima ridà V; "tira sempre" vale la media; nessuna politica supera l'ottimo."""
    T = 3
    R = np.array([1.2] * 3 + [0.8] * 7)
    cells = {(t, 0): R for t in range(T + 1)}
    P = stay_matrix(T)
    V, C, _ = backward_induction(cells, P, [0.0], T)
    opt = {(t, 0): R >= C[t, 0] for t in range(T + 1)}
    V_opt, _, _ = evaluate_policy(cells, opt, P, [0.0], T)
    assert np.allclose(V_opt, V)
    always = {(t, 0): np.ones(R.size, bool) for t in range(T + 1)}
    V_all, _, _ = evaluate_policy(cells, always, P, [0.0], T)
    assert np.allclose(V_all[:, 0], 0.92)
    rng = np.random.default_rng(0)
    for _ in range(200):
        pol = {(t, 0): rng.random(R.size) < 0.5 for t in range(T + 1)}
        V_pol, _, _ = evaluate_policy(cells, pol, P, [0.0], T)
        assert (V_pol <= V + 1e-12).all()
    print("test_policy_evaluation passed")


def test_absorbing_by_tau():
    """Mai tirare, fallo (assorbente) con prob. 0,1 al secondo.
    Valore del fallo costante 1: V_tau = 1 - 0,9^tau.
    Valore del fallo 2 solo partendo da tau >= 2: verifica della tabella per tau."""
    T = 6
    P = np.zeros((T + 1, 1, 2))
    P[:, 0, 0], P[:, 0, 1] = 0.9, 0.1
    R = {(t, 0): np.array([np.nan]) for t in range(T + 1)}
    never = {(t, 0): np.array([False]) for t in range(T + 1)}
    V, _, _ = evaluate_policy(R, never, P, [1.0], T)
    assert np.allclose(V[:, 0], 1 - 0.9 ** np.arange(T + 1))
    A = np.where(np.arange(T + 1)[:, None] >= 2, 2.0, 1.0)
    V2, _, _ = evaluate_policy(R, never, P, A, T)
    exp = [0.0]
    for t in range(1, T + 1):
        exp.append(0.9 * exp[-1] + 0.1 * (2.0 if t >= 2 else 1.0))
    assert np.allclose(V2[:, 0], exp)
    print("test_absorbing_by_tau passed")


def test_state_values():
    C = np.array([[0.0], [1.0]])
    v = state_values([0.5, 1.5, np.nan], [1, 1, 1], [0, 0, 0], C)
    assert np.allclose(v, [1.0, 1.5, 1.0])
    v = state_values([0.5, 1.5, np.nan], [1, 1, 1], [0, 0, 0], C, shoot=[True, False, False])
    assert np.allclose(v, [0.5, 1.0, 1.0])
    print("test_state_values passed")


if __name__ == "__main__":
    test_two_values()
    test_two_clusters()
    test_unavailable_and_empty()
    test_policy_evaluation()
    test_absorbing_by_tau()
    test_state_values()
    test_uniform(p_stay=1.0)
    V, C, exact = test_uniform(p_stay=0.9)

    print("\nE1 - tiri uniformi su [0, 3], palla persa con prob. 0,1 al secondo")
    print(" tau   V numerico   V esatto   soglia C_tau")
    for t in [0, 1, 2, 3, 5, 10, 15, 20, 24]:
        print(f"{t:4d}   {V[t]:10.4f}   {exact[t]:8.4f}   {C[t]:10.4f}")
