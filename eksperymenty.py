"""
Eksperymenty bez interfejsu graficznego – do rozdziału z wynikami.

Każde polecenie zapisuje przebieg do katalogu `wyniki/` (CSV + JSON z ustawieniami).
Wykresy z tych plików rysuje `wykresy.py`.

Przykłady:
    # trening agenta DQN na planszy 10x10 (2000 gier, po 16 naraz)
    python eksperymenty.py dqn --epizody 2000 --siatka 10 --rownolegle 16 --nazwa dqn_bazowy

    # ocena wytrenowanego modelu: 100 gier bez losowych ruchów
    python eksperymenty.py test --model models/dqn_bazowy_best_10x10.pth --gry 100 --siatka 10

    # agent A* (cykl Hamiltona + skróty) na tej samej planszy
    python eksperymenty.py astar --gry 100 --siatka 10
"""

import argparse
import contextlib
import io
import os

import numpy as np

import config
from agent import DQNAgent
from astar import wybierz_akcję as astar_akcja
from dziennik import Dziennik, nazwa_przebiegu, ustawienia_z_config
from snake_game import UproszczonySnake
from training import uruchom_epizody

MAKS_KROKÓW = 10000


def parametry_gry(siatka: int) -> dict:
    b = config.ROZMIAR_BLOKU
    return dict(szerokość=siatka * b, wysokość=siatka * b, rozmiar_bloku=b)


def trening(args):
    """Ten sam schemat co „Trening w tle” w GUI: porcja gier, potem uczenie."""
    agent = DQNAgent(11, 3, config.ROZMIAR_UKRYTY, urządzenie=args.urzadzenie)
    params = parametry_gry(args.siatka)
    liczba_pól = args.siatka * args.siatka
    nazwa = nazwa_przebiegu(args.nazwa, 'dqn', args.siatka)
    dziennik = Dziennik(nazwa, {
        'tryb': 'trening DQN', 'siatka': args.siatka, 'epizody': args.epizody,
        'gier_rownolegle': args.rownolegle, 'urzadzenie': agent.device.type,
        **ustawienia_z_config()})

    os.makedirs(config.KATALOG_MODELI, exist_ok=True)
    plik_best = os.path.join(config.KATALOG_MODELI, f'{args.nazwa}_best_{args.siatka}x{args.siatka}.pth')
    plik_final = os.path.join(config.KATALOG_MODELI, f'{args.nazwa}_final_{args.siatka}x{args.siatka}.pth')

    najlepszy, ep = 0, 0
    while ep < args.epizody:
        n = min(args.rownolegle, args.epizody - ep)
        doświadczenia, wyniki = uruchom_epizody(agent, params, n, MAKS_KROKÓW)
        for d in doświadczenia:
            agent.zapamiętaj(*d)

        straty = []
        for _ in range(min(len(doświadczenia), config.ITERACJE_UCZENIA)):
            s = agent.ucz_się()
            if s is not None:
                straty.append(s)
        średnia_strata = float(np.mean(straty)) if straty else None

        for w in wyniki:
            ep += 1
            if w > najlepszy:
                najlepszy = w
                with contextlib.redirect_stdout(io.StringIO()):
                    agent.save(plik_best)
            dziennik.zapisz(ep, w, najlepszy, liczba_pól,
                            wygrana=(w + 3 == liczba_pól),
                            epsilon=agent.epsilon, strata=średnia_strata)

        if ep % max(args.rownolegle * 10, 100) < args.rownolegle:
            print(f'epizod {ep}/{args.epizody}  najlepszy {najlepszy}  '
                  f'epsilon {agent.epsilon:.3f}')

    agent.save(plik_final)
    dziennik.zamknij()
    print(f'Zapisano przebieg: {dziennik.ścieżka}')


def _ocena(args, nazwa_trybu, wybierz_akcję, metadane):
    """Wspólna pętla oceny: args.gry gier, każda zapisana w CSV."""
    gra = UproszczonySnake(**parametry_gry(args.siatka))
    liczba_pól = args.siatka * args.siatka
    dziennik = Dziennik(nazwa_przebiegu(args.nazwa, nazwa_trybu, args.siatka),
                        {'siatka': args.siatka, 'gry': args.gry, **metadane})
    najlepszy, wygrane = 0, 0
    for nr in range(1, args.gry + 1):
        stan = gra.reset()
        koniec, wynik, kroki = False, 0, 0
        while not koniec and kroki < MAKS_KROKÓW * 10:
            stan, _, koniec, wynik = gra.krok(wybierz_akcję(gra, stan))
            kroki += 1
        najlepszy = max(najlepszy, wynik)
        wygrane += int(gra.wygrana)
        dziennik.zapisz(nr, wynik, najlepszy, liczba_pól, kroki=kroki, wygrana=gra.wygrana)
    dziennik.zamknij()
    print(f'{nazwa_trybu}: {args.gry} gier, wygrane {wygrane}, najlepszy {najlepszy}. '
          f'Zapisano: {dziennik.ścieżka}')


def test(args):
    agent = DQNAgent(11, 3, config.ROZMIAR_UKRYTY, urządzenie=args.urzadzenie)
    if not agent.wczytaj(args.model):
        raise SystemExit(1)
    agent.model.eval()     # wyłącza warstwy porzucania (dropout)
    agent.epsilon = 0.0    # bez losowych ruchów
    _ocena(args, 'test', lambda gra, stan: agent.pobierz_akcję(stan),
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
    t.set_defaults(funkcja=trening, nazwa='snake_model')

    o = sub.add_parser('test', help='ocena wytrenowanego modelu DQN')
    o.add_argument('--model', required=True)
    o.add_argument('--gry', type=int, default=100)
    o.set_defaults(funkcja=test, nazwa='dqn')

    a = sub.add_parser('astar', help='ocena agenta A*')
    a.add_argument('--gry', type=int, default=100)
    a.set_defaults(funkcja=astar, nazwa='astar')

    for s in (t, o, a):
        s.add_argument('--siatka', type=int, default=10, help='rozmiar planszy n×n')
        s.add_argument('--nazwa', help='przedrostek nazw plików wyników i modeli')
        s.add_argument('--urzadzenie', choices=['cuda', 'cpu'], default=None,
                       help='domyślnie według config.UŻYJ_GPU')

    args = p.parse_args()
    args.funkcja(args)


if __name__ == '__main__':
    main()
