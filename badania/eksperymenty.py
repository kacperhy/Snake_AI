"""
Eksperymenty bez interfejsu graficznego – do rozdziału z wynikami.

Każde polecenie zapisuje przebieg do katalogu `wyniki/` (CSV + JSON z ustawieniami).
Wykresy z tych plików rysuje `wykresy.py`.

Przykłady:
    # trening agenta DQN na planszy 10x10 (2000 gier, po 16 naraz)
    python badania/eksperymenty.py dqn --epizody 2000 --siatka 10 --rownolegle 16 --nazwa dqn_bazowy

    # ocena wytrenowanego modelu: 100 gier bez losowych ruchów
    python badania/eksperymenty.py test --model badania/models/dqn_bazowy_dqn_10x10_<data>_bestavg.pth --gry 100 --siatka 10

    # ta sama ocena z limitem 1200 ruchów na grę (jak w pracy Du i in.)
    python badania/eksperymenty.py astar --gry 100 --siatka 10 --limit-krokow 1200

    # agent A* (cykl Hamiltona + skróty) na tych samych 100 grach (te same ziarna)
    python badania/eksperymenty.py astar --gry 100 --siatka 10

Modele zapisywane przy treningu:
    <przebieg>_bestavg.pth – najwyższa średnia w grach walidacyjnych
                             (stałe wagi, bez losowych ruchów, stałe ziarna),
    <przebieg>_best.pth    – wagi, którymi rozegrano grę z rekordem,
    <przebieg>_final.pth   – stan po ostatnim epizodzie.
<przebieg> to ta sama nazwa co plików CSV i JSON w wyniki/ (z datą i godziną).
"""

import argparse
import contextlib
import csv
import io
import os
import random

import sys

import numpy as np
import torch

# Moduły aplikacji (agent, gra, planer) leżą katalog wyżej
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from agent import DQNAgent  # noqa: E402
from astar import wybierz_akcję as astar_akcja  # noqa: E402
from dziennik import Dziennik, nazwa_przebiegu, ustawienia_z_config, zamknij_otwarte  # noqa: E402
from snake_game import UproszczonySnake  # noqa: E402
from training import uruchom_epizody, ukończone  # noqa: E402

MAKS_KROKÓW = 10000            # limit ruchów jednej gry w treningu
MAKS_KROKÓW_OCENY = 100000     # limit ruchów jednej gry przy ocenie (A* na 20x20 potrzebuje ~37 tys.)
ZIARNO_WALIDACJI = 10_000      # ziarna gier walidacyjnych: 10000, 10001, ...
ZIARNO_TESTU = 20_000          # ziarna gier testowych:     20000, 20001, ...


def parametry_gry(siatka: int) -> dict:
    b = config.ROZMIAR_BLOKU
    return dict(szerokość=siatka * b, wysokość=siatka * b, rozmiar_bloku=b)


def _po_cichu(funkcja, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return funkcja(*a)


def gry_walidacyjne(agent, params, liczba_gier, maks_kroków=MAKS_KROKÓW):
    """
    Rozgrywa gry o stałych ziarnach stałymi wagami, bez losowych ruchów
    i bez dropoutu. Gry nie korzystają ze wspólnego modułu `random`, więc
    walidacja nie zmienia przebiegu treningu.

    Returns:
        list[dict]: Po jednym słowniku na grę ('wynik', 'kroki', 'wygrana', 'powód').
    """
    # Każda gra ma własny generator pożywienia – przebieg gry nr i zależy tylko
    # od ziarna ZIARNO_WALIDACJI + i i od decyzji agenta, nie od innych gier.
    gry = [UproszczonySnake(**params, rng=random.Random(ZIARNO_WALIDACJI + i))
           for i in range(liczba_gier)]

    stany = [g._pobierz_stan() for g in gry]
    kroki = [0] * liczba_gier
    powody = [None] * liczba_gier
    aktywne = list(range(liczba_gier))
    while aktywne:
        t = agent.pobierz_akcje_zachłannie(np.stack([stany[i] for i in aktywne]))
        nadal = []
        for i, akcja in zip(aktywne, t):
            stany[i], _, koniec, _ = gry[i].krok(int(akcja))
            kroki[i] += 1
            if koniec:
                powody[i] = gry[i].powód_końca
            elif kroki[i] >= maks_kroków:
                powody[i] = 'limit_kroków'
            else:
                nadal.append(i)
        aktywne = nadal
    return [{'wynik': g.wynik, 'kroki': k, 'wygrana': g.wygrana, 'powód': p}
            for g, k, p in zip(gry, kroki, powody)]


def trening(args):
    """Ten sam schemat co „Trening w tle” w GUI: porcja gier, potem uczenie."""
    # Ziarno treningu: wagi początkowe, eksploracja i pożywienie w grach treningowych
    random.seed(args.ziarno)
    np.random.seed(args.ziarno)
    torch.manual_seed(args.ziarno)
    rng_gier = random.Random(args.ziarno)

    agent = DQNAgent(11, 3, config.ROZMIAR_UKRYTY, urządzenie=args.urzadzenie)
    params = parametry_gry(args.siatka)
    liczba_pól = args.siatka * args.siatka
    nazwa = nazwa_przebiegu(args.nazwa, 'dqn', args.siatka)
    dziennik = Dziennik(nazwa, {
        'tryb': 'trening DQN', 'siatka': args.siatka, 'epizody': args.epizody,
        'gier_rownolegle': args.rownolegle, 'urzadzenie': agent.device.type,
        'walidacja_co': args.walidacja_co, 'gry_walidacyjne': args.gry_walidacyjne,
        'ziarno_treningu': args.ziarno,
        'ziarno_walidacji': ZIARNO_WALIDACJI, 'maks_krokow': MAKS_KROKÓW,
        **ustawienia_z_config()})

    # Modele mają ten sam identyfikator co CSV i JSON (data i godzina w nazwie),
    # więc kolejny przebieg z tymi samymi ustawieniami ich nie nadpisze.
    os.makedirs(config.KATALOG_MODELI, exist_ok=True)
    plik_best = os.path.join(config.KATALOG_MODELI, f'{nazwa}_best.pth')
    plik_final = os.path.join(config.KATALOG_MODELI, f'{nazwa}_final.pth')
    plik_bestavg = os.path.join(config.KATALOG_MODELI, f'{nazwa}_bestavg.pth')

    # Walidacja: osobny plik CSV z jednym wierszem na każdy punkt kontrolny
    ścieżka_wal = dziennik.ścieżka[:-4] + '_walidacja.csv'
    plik_wal = open(ścieżka_wal, 'w', newline='', encoding='utf-8')
    csv_wal = csv.writer(plik_wal)
    csv_wal.writerow(['epizod', 'srednia', 'odchylenie', 'mediana', 'maks', 'wygrane', 'najlepsza_srednia'])
    najlepsza_średnia, następna_walidacja = -1.0, args.walidacja_co

    najlepszy, ep = 0, 0
    while ep < args.epizody:
        n = min(args.rownolegle, args.epizody - ep)
        doświadczenia, gry = uruchom_epizody(agent, params, n, MAKS_KROKÓW,
                                             ziarna=[rng_gier.getrandbits(32) for _ in range(n)])
        gry = ukończone(gry)            # bez stop_ev wszystkie są ukończone
        for d in doświadczenia:
            agent.zapamiętaj(*d)
        epsilon_gry = agent.epsilon

        # Rekord zapisujemy przed uczeniem – dokładnie wagi, którymi grano
        najlepszy_przed = najlepszy
        if gry and max(g['wynik'] for g in gry) > najlepszy:
            najlepszy = max(g['wynik'] for g in gry)
            _po_cichu(agent.save, plik_best)

        straty = []
        for _ in range(min(len(doświadczenia), config.ITERACJE_UCZENIA)):
            s = agent.ucz_się()
            if s is not None:
                straty.append(s)
        średnia_strata = float(np.mean(straty)) if straty else None

        for g in gry:
            ep += 1
            najlepszy_przed = max(najlepszy_przed, g['wynik'])
            dziennik.zapisz(ep, g['wynik'], najlepszy_przed, liczba_pól,
                            kroki=g['kroki'], wygrana=g['wygrana'], powód=g['powód'],
                            epsilon=epsilon_gry, strata=średnia_strata)

        if args.walidacja_co > 0 and (ep >= następna_walidacja or ep >= args.epizody):
            while następna_walidacja <= ep:
                następna_walidacja += args.walidacja_co
            w = [g['wynik'] for g in gry_walidacyjne(agent, params, args.gry_walidacyjne)]
            średnia = float(np.mean(w))
            if średnia > najlepsza_średnia:
                najlepsza_średnia = średnia
                _po_cichu(agent.save, plik_bestavg)
            csv_wal.writerow([ep, round(średnia, 3), round(float(np.std(w)), 3),
                              float(np.median(w)), max(w),
                              sum(x + 3 == liczba_pól for x in w), round(najlepsza_średnia, 3)])
            plik_wal.flush()

        if ep % max(args.rownolegle * 10, 100) < args.rownolegle:
            print(f'epizod {ep}/{args.epizody}  najlepszy {najlepszy}  '
                  f'epsilon {agent.epsilon:.3f}')

    agent.save(plik_final)
    dziennik.zamknij(najlepsza_srednia_walidacji=najlepsza_średnia if args.walidacja_co > 0 else None,
                     rekord=najlepszy)
    plik_wal.close()
    print(f'Zapisano przebieg: {dziennik.ścieżka}')
    if args.walidacja_co > 0:
        print(f'Walidacja: {ścieżka_wal}, najlepsza średnia {najlepsza_średnia:.2f} -> {plik_bestavg}')


def _ocena(args, nazwa_trybu, wybierz_akcję, metadane):
    """
    Wspólna pętla oceny: args.gry gier, każda zapisana w CSV.

    Gra nr k losuje pożywienie z własnego generatora o ziarnie args.ziarno_testu + k
    (domyślnie ZIARNO_TESTU + k),
    więc DQN i A* oceniane są na tych samych układach początkowych pożywienia. Po różnych
    ruchach dalsze pozycje pożywienia mogą się już różnić (zmieniają się wolne pola).
    """
    liczba_pól = args.siatka * args.siatka
    dziennik = Dziennik(nazwa_przebiegu(args.nazwa, nazwa_trybu, args.siatka),
                        {'siatka': args.siatka, 'gry': args.gry, 'ziarno_testu': args.ziarno_testu,
                         'maks_krokow': args.limit_krokow, **ustawienia_z_config(), **metadane})
    najlepszy, wygrane = 0, 0
    for nr in range(1, args.gry + 1):
        gra = UproszczonySnake(**parametry_gry(args.siatka), rng=random.Random(args.ziarno_testu + nr))
        stan = gra._pobierz_stan()
        koniec, wynik, kroki = False, 0, 0
        while not koniec and kroki < args.limit_krokow:
            stan, _, koniec, wynik = gra.krok(wybierz_akcję(gra, stan))
            kroki += 1
        powód = gra.powód_końca if koniec else 'limit_kroków'
        najlepszy = max(najlepszy, wynik)
        wygrane += int(gra.wygrana)
        dziennik.zapisz(nr, wynik, najlepszy, liczba_pól, kroki=kroki,
                        wygrana=gra.wygrana, powód=powód)
    dziennik.zamknij()
    print(f'{nazwa_trybu}: {args.gry} gier, wygrane {wygrane}, najlepszy {najlepszy}. '
          f'Zapisano: {dziennik.ścieżka}')


def test(args):
    agent = DQNAgent(11, 3, config.ROZMIAR_UKRYTY, urządzenie=args.urzadzenie)
    if not agent.wczytaj(args.model):
        raise SystemExit(1)
    agent.model.eval()     # wyłącza warstwy porzucania (dropout)
    agent.epsilon = 0.0    # bez losowych ruchów
    _ocena(args, 'test', lambda gra, stan: int(agent.pobierz_akcje_zachłannie(stan[None])[0]),
           {'tryb': 'ocena DQN', 'model': args.model})


def astar(args):
    _ocena(args, 'astar', lambda gra, stan: astar_akcja(gra)[0],
           {'tryb': 'ocena A* + cykl Hamiltona'})


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='polecenie', required=True)

    t = sub.add_parser('dqn', help='trening agenta DQN')
    t.add_argument('--epizody', type=int, default=2000)
    t.add_argument('--rownolegle', type=int, default=16)
    t.add_argument('--walidacja-co', type=int, default=200,
                   help='co ile epizodów gry walidacyjne (0 = bez walidacji)')
    t.add_argument('--gry-walidacyjne', type=int, default=20)
    t.add_argument('--ziarno', type=int, default=0, help='ziarno treningu (kolejne powtórzenia: 0, 1, 2, ...)')
    t.set_defaults(funkcja=trening, nazwa='snake_model')

    o = sub.add_parser('test', help='ocena wytrenowanego modelu DQN')
    o.add_argument('--model', required=True)
    o.add_argument('--gry', type=int, default=100)
    o.set_defaults(funkcja=test, nazwa='dqn')

    a = sub.add_parser('astar', help='ocena agenta A*')
    a.add_argument('--gry', type=int, default=100)
    for s in (o, a):
        s.add_argument('--limit-krokow', type=int, default=MAKS_KROKÓW_OCENY,
                       help='limit ruchów jednej gry; gra ucięta ma powód „limit_kroków”')
        s.add_argument('--ziarno-testu', type=int, default=ZIARNO_TESTU,
                       help='gra nr k używa ziarna ZIARNO+k (np. 20100 = druga seria 100 gier)')
    a.set_defaults(funkcja=astar, nazwa='astar')

    for s in (t, o, a):
        s.add_argument('--siatka', type=int, default=10, help='rozmiar planszy n×n')
        s.add_argument('--nazwa', help='przedrostek nazw plików wyników i modeli')
        s.add_argument('--urzadzenie', choices=['cuda', 'cpu'], default=None,
                       help='domyślnie według config.UŻYJ_GPU')

    args = p.parse_args()
    for nazwa in ('epizody', 'rownolegle', 'gry', 'siatka', 'gry_walidacyjne', 'limit_krokow'):
        if getattr(args, nazwa, 1) < 1:
            p.error(f'--{nazwa.replace("_", "-")} musi być dodatnie')
    if getattr(args, 'walidacja_co', 0) < 0:
        p.error('--walidacja-co nie może być ujemne')
    # Sprawdzenie PRZED utworzeniem plików w wyniki/, żeby błędne argumenty
    # nie zostawiały pustych dzienników
    if args.siatka < 4:
        p.error('--siatka musi wynosić co najmniej 4 (wąż startuje na 3 polach)')
    if args.polecenie == 'astar' and args.siatka % 2:
        p.error('planer A* z cyklem Hamiltona wymaga parzystego boku planszy')
    for nazwa in ('ziarno', 'ziarno_testu'):
        if not 0 <= getattr(args, nazwa, 0) < 2**32:
            p.error(f'--{nazwa.replace("_", "-")} musi mieścić się w zakresie 0..4294967295')
    if args.polecenie == 'test' and not os.path.isfile(args.model):
        p.error(f'nie ma pliku modelu: {args.model}')
    try:
        args.funkcja(args)
    except KeyboardInterrupt:
        zamknij_otwarte('przerwany (Ctrl+C)')
        raise
    except BaseException as e:
        zamknij_otwarte(f'błąd: {type(e).__name__}: {e}')
        raise


if __name__ == '__main__':
    main()
