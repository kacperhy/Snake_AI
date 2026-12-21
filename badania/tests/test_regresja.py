"""
Testy regresji – krótkie, działają na CPU w kilka sekund.

Uruchomienie z katalogu repozytorium:
    python badania/tests/test_regresja.py
albo, jeśli zainstalowano pytest:
    python -m pytest badania/tests
"""

import copy
import os
import random
import sys
import tempfile
import threading

import numpy as np

_BADANIA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BADANIA)                        # eksperymenty.py
sys.path.insert(0, os.path.dirname(_BADANIA))       # moduły aplikacji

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
    g.jedzenie = [0, 0]                       # poza pętlą, po której krąży wąż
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


class _OmijajPrzeszkody:
    """Prosta stała polityka: pierwszy kierunek bez zagrożenia (zjada część pożywienia)."""
    def pobierz_akcje_zachłannie(self, stany):
        return [next((i for i in (0, 1, 2) if not s[i]), 0) for s in stany]

    def pobierz_akcje(self, stany):
        return self.pobierz_akcje_zachłannie(stany)


def test_walidacja_powtarzalna_i_niezależna():
    """Przypadek z recenzji: dwie walidacje muszą dać identyczne gry, także po zjedzeniu pożywienia."""
    from eksperymenty import gry_walidacyjne, parametry_gry
    for ziarno in (5, 42):
        random.seed(ziarno)
        przed = random.getstate()
        w1 = gry_walidacyjne(_OmijajPrzeszkody(), parametry_gry(8), 20, maks_kroków=200)
        assert random.getstate() == przed
        w2 = gry_walidacyjne(_OmijajPrzeszkody(), parametry_gry(8), 20, maks_kroków=200)
        assert w1 == w2
        assert any(g['wynik'] > 0 for g in w1)  # test obejmuje losowanie po zjedzeniu
    # gra nr 0 przebiega tak samo samodzielnie i w grupie 20 gier
    sama = gry_walidacyjne(_OmijajPrzeszkody(), parametry_gry(8), 1, maks_kroków=200)
    assert sama[0] == w1[0]


def test_kolektor_z_ziarnami_powtarzalny():
    p = dict(szerokość=8 * B, wysokość=8 * B, rozmiar_bloku=B)
    a = uruchom_epizody(_OmijajPrzeszkody(), p, 6, maks_kroków=300, ziarna=list(range(6)))
    b = uruchom_epizody(_OmijajPrzeszkody(), p, 6, maks_kroków=300, ziarna=list(range(6)))
    assert a[1] == b[1] and len(a[0]) == len(b[0])


def test_za_mała_plansza():
    for kolumny, wiersze in ((3, 3), (1, 1), (3, 10)):
        try:
            UproszczonySnake(kolumny * B, wiersze * B, B)
        except ValueError:
            continue
        raise AssertionError(f'{kolumny}x{wiersze} powinno być odrzucone')
    UproszczonySnake(4 * B, 1 * B, B)       # najmniejsza dopuszczalna


def test_cli_pięć_gier_w_grupach_po_cztery():
    """Krótki trening z konsoli: 5 epizodów w grupach po 4 = 5 wierszy CSV i 3 pliki modeli."""
    import contextlib, csv, io, json
    import config
    import dziennik
    import eksperymenty
    stare = (config.KATALOG_MODELI, dziennik.KATALOG_WYNIKÓW)
    with tempfile.TemporaryDirectory() as d:
        # Wyniki i modele testu trafiają do katalogu tymczasowego, nie do badania/
        config.KATALOG_MODELI = os.path.join(d, 'models')
        dziennik.KATALOG_WYNIKÓW = os.path.join(d, 'wyniki')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                sys.argv = ['eksperymenty.py', 'dqn', '--epizody', '5', '--rownolegle', '4',
                            '--siatka', '6', '--walidacja-co', '2', '--gry-walidacyjne', '2',
                            '--nazwa', 't', '--urzadzenie', 'cpu']
                eksperymenty.main()
            wyniki = dziennik.KATALOG_WYNIKÓW
            csv_plik = [f for f in os.listdir(wyniki) if f.endswith('.csv') and 'walidacja' not in f][0]
            with open(os.path.join(wyniki, csv_plik), encoding='utf-8') as f:
                wiersze = list(csv.DictReader(f))
            assert [int(w['epizod']) for w in wiersze] == [1, 2, 3, 4, 5]
            with open(os.path.join(wyniki, csv_plik[:-4] + '.json'), encoding='utf-8') as f:
                meta = json.load(f)
            assert meta['epizody_zapisane'] == 5 and meta['powod_zatrzymania'] == 'zakończony'
            modele = sorted(os.listdir(config.KATALOG_MODELI))
            assert len(modele) == 3 and all(m.startswith(csv_plik[:-4]) for m in modele), modele
        finally:
            config.KATALOG_MODELI, dziennik.KATALOG_WYNIKÓW = stare

def test_jedzenie_przy_przejściu_z_10_na_11():
    """Przypadek z recenzji: zjedzenie pożywienia ma pierwszeństwo przed limitem głodu."""
    g = _gra(8)
    g.snake = [[160, 160], [120, 160], [80, 160], [40, 160], [40, 120],
               [40, 80], [80, 80], [120, 80], [160, 80], [200, 80]]
    g.głowa = g.snake[0].copy()
    g.Kierunek, g.jedzenie = Kierunek.PRAWO, [200, 160]
    g.wynik, g.kroki_bez_jedzenia = 7, 550
    _, nagroda, koniec, wynik = g.krok(0)
    assert (nagroda, koniec, wynik) == (10, False, 8)
    assert g.kroki_bez_jedzenia == 0 and g.powód_końca is None
    assert len(g.snake) == wynik + 3


def test_zapełnienie_ostatniego_pola():
    """Ostatnie wolne pole: wygrana, nawet gdy licznik głodu jest ponad limitem."""
    g = UproszczonySnake(4 * B, 2 * B, B)
    g.snake = [[40, 0], [80, 0], [120, 0], [120, 40], [80, 40], [40, 40], [0, 40]]
    g.głowa = g.snake[0].copy()
    g.Kierunek, g.jedzenie = Kierunek.LEWO, [0, 0]
    g.wynik, g.kroki_bez_jedzenia = 4, 10_000
    _, nagroda, koniec, wynik = g.krok(0)
    assert (nagroda, koniec, wynik) == (10, True, 5)
    assert g.wygrana and g.powód_końca == 'wygrana' and len(g.snake) == 8


def test_epsilon_nie_spada_poniżej_minimum():
    agent = _agent()
    agent.epsilon = agent.epsilon_min * 1.0001
    agent.wykonane_kroki = 0
    for _ in range(5000):
        agent.zapamiętaj(np.zeros(11, np.float32), 0, 0.0, np.zeros(11, np.float32), False)
    agent.rozmiar_partii = 32
    for _ in range(10):
        agent.ucz_się()
    assert agent.epsilon == agent.epsilon_min


def test_różne_identyfikatory_przebiegów():
    from dziennik import nazwa_przebiegu
    nazwy = {nazwa_przebiegu('x', 'dqn', 8) for _ in range(50)}
    assert len(nazwy) == 50                     # ta sama sekunda, różne nazwy


def test_cli_błędne_argumenty_nie_tworzą_plików():
    import contextlib, io
    import dziennik
    import eksperymenty
    stary = dziennik.KATALOG_WYNIKÓW
    with tempfile.TemporaryDirectory() as d:
        dziennik.KATALOG_WYNIKÓW = os.path.join(d, 'wyniki')
        try:
            for argv in (['astar', '--siatka', '3'], ['astar', '--siatka', '5'],
                         ['dqn', '--siatka', '2'], ['test', '--model', 'nie_ma.pth']):
                sys.argv = ['eksperymenty.py', *argv]
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        eksperymenty.main()
                except SystemExit as e:
                    assert e.code == 2, argv
                else:
                    raise AssertionError(f'{argv} powinno zakończyć się błędem')
            assert not os.path.exists(dziennik.KATALOG_WYNIKÓW)
        finally:
            dziennik.KATALOG_WYNIKÓW = stary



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
