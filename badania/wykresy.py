"""
Wykresy do rozdziału z wynikami – z plików CSV zapisanych w `wyniki/`.

Przykłady:
    # przebieg treningu (wynik, średnia ruchoma, epsilon, strata)
    python wykresy.py trening wyniki/dqn_bazowy_dqn_10x10_*.csv

    # porównanie kilku treningów na jednym wykresie (np. różne architektury)
    python wykresy.py porownanie wyniki/a.csv wyniki/b.csv --etykiety "256" "512"

    # porównanie ocen (np. DQN vs A*): wykres pudełkowy + tabela w LaTeX-u
    python wykresy.py ocena wyniki/dqn_test_*.csv wyniki/astar_astar_*.csv --etykiety DQN A*

Wykresy trafiają do katalogu `badania/wykresy/` jako PDF (do LaTeX-a) i PNG (podgląd).
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

KATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wykresy')
OKNO = 100   # szerokość średniej ruchomej (w epizodach)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.grid': True,
    'grid.alpha': 0.3, 'figure.dpi': 150, 'savefig.bbox': 'tight',
    'axes.formatter.use_locale': False,
})


def wczytaj(ścieżka):
    """CSV → słownik kolumn (listy liczb; puste pola jako NaN)."""
    with open(ścieżka, encoding='utf-8') as f:
        wiersze = list(csv.DictReader(f))
    if not wiersze:
        raise ValueError(f'{ścieżka}: plik nie zawiera żadnej zakończonej gry')
    kolumny = {}
    for k in wiersze[0]:
        if k == 'powod_konca':                 # kolumna tekstowa
            kolumny[k] = np.array([w[k] for w in wiersze])
            continue
        kolumny[k] = np.array([float(w[k]) if w[k] != '' else np.nan for w in wiersze])
    return kolumny


def średnia_ruchoma(x, okno=OKNO):
    okno = max(1, min(okno, len(x)))
    return np.convolve(x, np.ones(okno) / okno, mode='valid')


def _przecinek(oś):
    """Polski zapis liczb: przecinek dziesiętny na osiach."""
    for o in (oś.xaxis, oś.yaxis):
        o.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f'{v:g}'.replace('.', ',')))


def zapisz(fig, nazwa):
    os.makedirs(KATALOG, exist_ok=True)
    for rozsz in ('pdf', 'png'):
        fig.savefig(os.path.join(KATALOG, f'{nazwa}.{rozsz}'))
    plt.close(fig)
    print(f'Zapisano: {KATALOG}/{nazwa}.pdf i .png')


def wykres_treningu(args):
    for ścieżka in args.pliki:
        d = wczytaj(ścieżka)
        nazwa = os.path.splitext(os.path.basename(ścieżka))[0]
        ep = d['epizod']

        fig, osie = plt.subplots(3, 1, figsize=(6.5, 7), sharex=True)
        osie[0].plot(ep, d['wynik'], lw=0.5, alpha=0.4, label='wynik epizodu')
        sr = średnia_ruchoma(d['wynik'])
        osie[0].plot(ep[len(ep) - len(sr):], sr, lw=1.5, label=f'średnia ruchoma ({OKNO} ep.)')
        osie[0].set_ylabel('Wynik [pkt]')
        osie[0].legend(loc='upper left')

        osie[1].plot(ep, d['epsilon'], lw=1.2)
        osie[1].set_ylabel(r'Współczynnik $\varepsilon$')

        osie[2].plot(ep, d['strata'], lw=0.8)
        osie[2].set_ylabel('Strata')
        osie[2].set_xlabel('Epizod')
        for o in osie:
            _przecinek(o)
        zapisz(fig, f'trening_{nazwa}')


def wykres_porównania(args):
    etykiety = args.etykiety or [os.path.basename(p) for p in args.pliki]
    fig, oś = plt.subplots(figsize=(6.5, 3.5))
    for ścieżka, etykieta in zip(args.pliki, etykiety):
        d = wczytaj(ścieżka)
        sr = średnia_ruchoma(d['wynik'])
        oś.plot(d['epizod'][len(d['epizod']) - len(sr):], sr, lw=1.5, label=etykieta)
    oś.set_xlabel('Epizod')
    oś.set_ylabel(f'Średni wynik ({OKNO} ep.) [pkt]')
    oś.legend()
    _przecinek(oś)
    zapisz(fig, args.nazwa or 'porownanie_treningow')


def wykres_oceny(args):
    etykiety = args.etykiety or [os.path.basename(p) for p in args.pliki]
    dane = [wczytaj(p) for p in args.pliki]

    fig, oś = plt.subplots(figsize=(5.5, 3.5))
    oś.boxplot([100 * d['zapelnienie'] for d in dane], tick_labels=etykiety)
    oś.set_ylabel('Zapełnienie planszy [%]')
    _przecinek(oś)
    oś.xaxis.set_major_formatter(matplotlib.ticker.NullFormatter())
    oś.set_xticks(range(1, len(etykiety) + 1), etykiety)
    zapisz(fig, args.nazwa or 'ocena_porownanie')

    # Tabela gotowa do wklejenia w pracy (przecinek dziesiętny, polskie nagłówki)
    def l(x, miejsca=1):
        return f'{x:.{miejsca}f}'.replace('.', ',')
    wiersze = []
    for et, d in zip(etykiety, dane):
        w, z = d['wynik'], 100 * d['zapelnienie']
        wiersze.append(f'\t\t{et} & {l(w.mean())} & {l(w.std())} & {int(w.max())} & '
                       f'{l(z.mean())} & {int(d["wygrana"].sum())}/{len(w)} \\\\')
    tabela = '\n'.join([
        '\\begin{tabular}{|l|c|c|c|c|c|}', '\t\t\\hline',
        '\t\tAgent & Średni wynik & Odch. std. & Maks. & Zapełnienie [\\%] & Wygrane \\\\',
        '\t\t\\hline', *wiersze, '\t\t\\hline', '\t\\end{tabular}'])
    os.makedirs(KATALOG, exist_ok=True)
    plik = os.path.join(KATALOG, (args.nazwa or 'ocena_porownanie') + '_tabela.tex')
    with open(plik, 'w', encoding='utf-8') as f:
        f.write(tabela + '\n')
    print(f'Zapisano tabelę: {plik}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='rodzaj', required=True)
    for nazwa, funkcja in (('trening', wykres_treningu), ('porownanie', wykres_porównania),
                           ('ocena', wykres_oceny)):
        s = sub.add_parser(nazwa)
        s.add_argument('pliki', nargs='+')
        s.add_argument('--etykiety', nargs='+')
        s.add_argument('--nazwa', help='nazwa pliku wynikowego (bez rozszerzenia)')
        s.set_defaults(funkcja=funkcja)
    args = p.parse_args()
    args.funkcja(args)


if __name__ == '__main__':
    main()
