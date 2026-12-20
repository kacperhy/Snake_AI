"""
Testy regresji – krótkie, działają na CPU w kilka sekund.

Uruchomienie z katalogu repozytorium:
    python tests/test_regresja.py
albo, jeśli zainstalowano pytest:
    python -m pytest tests
"""

import copy
import os
import random
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                                    # noqa: E402
from agent import DQNAgent                      # noqa: E402
from astar import wybierz_akcję                 # noqa: E402
from snake_game import Kierunek, UproszczonySnake  # noqa: E402
from training import ukończone, uruchom_epizody    # noqa: E402

B = 40  # rozmiar pola w pikselach


def _gra(n=10):
    return UproszczonySnake(n * B, n * B, B)


def _agent():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return DQNAgent(11, 3, 64, urządzenie='cpu')


def test_ogon_nie_jest_zagrożeniem():
    """Przypadek z recenzji: pole ogona zwalnia się w tym samym ruchu."""
    g = _gra()
    g.snake = [[120, 120], [80, 120], [80, 160], [120, 160]]
    g.Kierunek, g.jedzenie = Kierunek.PRAWO, [240, 200]
    assert g._pobierz_stan()[1] == 0          # w prawo (w dół ekranu) jest ogon
    _, nagroda, koniec, _ = g.krok(1)
    assert not koniec and nagroda == 0.1


def test_nieruchomy_segment_jest_zagrożeniem():
    g = _gra()
    g.snake = [[120, 120], [80, 120], [80, 160], [120, 160], [160, 160]]
    g.Kierunek, g.jedzenie = Kierunek.PRAWO, [240, 40]
    assert g._pobierz_stan()[1] == 1          # (120,160) nie jest ogonem
    _, nagroda, koniec, _ = g.krok(1)
    assert koniec and nagroda == -10 and g.powód_końca == 'kolizja'


def test_ściana():
    g = _gra(6)
    g.snake = [[200, 80], [160, 80], [120, 80]]
    g.Kierunek, g.jedzenie = Kierunek.PRAWO, [0, 0]
    assert g._pobierz_stan()[0] == 1
    assert g.krok(0)[2] and g.powód_końca == 'kolizja'


def test_cecha_zagrożenia_zgodna_z_krokiem():
    """Dla losowych gier: cecha zagrożenia == czy ruch faktycznie kończy grę kolizją."""
    rng = random.Random(1)
    for seed in range(30):
        random.seed(seed)
        g = _gra(8)
        for _ in range(300):
            stan = g._pobierz_stan()
            for akcja, cecha in ((0, 0), (1, 1), (2, 2)):
                kopia = copy.deepcopy(g)
                kopia.krok(akcja)
                assert bool(stan[cecha]) == (kopia.powód_końca == 'kolizja'), (seed, akcja)
            _, _, koniec, _ = g.krok(rng.choice([0, 0, 1, 2]))
            if koniec:
                break


def test_głód():
    g = _gra(10)
    for krok in range(1, 1000):
        _, nagroda, koniec, _ = g.krok(1)     # ciągle w prawo = kręcenie się w kółko
        if koniec:
            break
    assert g.powód_końca == 'głód' and nagroda == -10 and krok == 3 * 100 + 1


def test_wygrana_planera():
    for seed in range(10):
        random.seed(seed)
        g = _gra(6)
        while not g.krok(wybierz_akcję(g)[0])[2]:
            pass
        assert g.wygrana and g.powód_końca == 'wygrana' and g.wynik == 36 - 3


def test_kolektor_limit_kroków():
    agent = _agent()
    doś, gry = uruchom_epizody(agent, dict(szerokość=8 * B, wysokość=8 * B, rozmiar_bloku=B),
                               4, maks_kroków=1)
    assert [g['powód'] for g in gry] == ['limit_kroków'] * 4
    assert all(not d[4] for d in doś)          # ucięcie nie jest stanem końcowym


def test_kolektor_przerwanie():
    agent = _agent()
    stop = threading.Event()
    stop.set()
    _, gry = uruchom_epizody(agent, dict(szerokość=8 * B, wysokość=8 * B, rozmiar_bloku=B),
                             4, stop_ev=stop)
    assert [g['powód'] for g in gry] == ['przerwana'] * 4 and ukończone(gry) == []


def test_wybór_akcji_bez_dropoutu():
    agent = _agent()
    agent.model.train()
    stany = np.random.default_rng(0).integers(0, 2, (256, 11)).astype(np.float32)
    a1 = agent.pobierz_akcje_zachłannie(stany)
    a2 = agent.pobierz_akcje_zachłannie(stany)
    assert (a1 == a2).all() and agent.model.training   # tryb treningu przywrócony
    agent.epsilon = 0.0
    assert (agent.pobierz_akcje(stany) == a1).all()


def test_zapis_i_odczyt():
    agent = _agent()
    stany = torch.rand(32, 11)
    with tempfile.TemporaryDirectory() as d:
        plik = os.path.join(d, 'm.pth')
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            agent.save(plik)
            drugi = _agent()
            assert drugi.wczytaj(plik)
    q1 = agent._oceń_bez_porzucania(stany)
    q2 = drugi._oceń_bez_porzucania(stany)
    assert torch.allclose(q1, q2)


def test_walidacja_nie_zmienia_generatora():
    from eksperymenty import gry_walidacyjne, parametry_gry
    agent = _agent()
    random.seed(5)
    przed = random.getstate()
    w1 = gry_walidacyjne(agent, parametry_gry(8), 3, maks_kroków=200)
    assert random.getstate() == przed
    w2 = gry_walidacyjne(agent, parametry_gry(8), 3, maks_kroków=200)
    assert w1 == w2                            # te same ziarna i wagi = te same gry


if __name__ == '__main__':
    testy = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)]
    błędy = 0
    for nazwa, f in testy:
        try:
            f()
            print(f'OK    {nazwa}')
        except Exception as e:  # noqa: BLE001
            błędy += 1
            print(f'BŁĄD  {nazwa}: {e!r}')
    print(f'\n{len(testy) - błędy}/{len(testy)} testów przeszło')
    sys.exit(1 if błędy else 0)
