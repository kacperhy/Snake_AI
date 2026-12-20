"""
Moduł zapisujący przebieg treningu i testów do plików CSV.

Każde uruchomienie tworzy w katalogu `wyniki/` dwa pliki:
  - <nazwa>.csv  – jeden wiersz na epizod (grę),
  - <nazwa>.json – ustawienia, z którymi uruchomiono trening (do opisu w pracy).

Pliki CSV czyta skrypt `wykresy.py`, który rysuje z nich wykresy.
"""

import csv
import json
import os
import time
from datetime import datetime

import config

KATALOG_WYNIKÓW = 'wyniki'

KOLUMNY = ['epizod', 'wynik', 'najlepszy', 'dlugosc', 'zapelnienie',
           'kroki', 'wygrana', 'powod_konca', 'epsilon', 'strata', 'czas_s']


def nazwa_przebiegu(baza: str, tryb: str, siatka: int) -> str:
    """Np. 'snake_model_dqn_10x10_2026-12-20_21-30-05'."""
    znacznik = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    return f'{baza}_{tryb}_{siatka}x{siatka}_{znacznik}'


def ustawienia_z_config() -> dict:
    """Hiperparametry z config.py – zapisywane razem z wynikami."""
    klucze = ['ROZMIAR_BUFORA_DOŚWIADCZEŃ', 'ROZMIAR_UKRYTY', 'WSPÓŁCZYNNIK_UCZENIA',
              'ROZMIAR_PARTII', 'GAMMA', 'EPSILON_START', 'EPSILON_MIN',
              'SPADEK_EPSILON', 'ITERACJE_UCZENIA', 'RANDOM_SEED']
    return {k: getattr(config, k) for k in klucze if hasattr(config, k)}


class Dziennik:
    """Zapisuje wiersz po każdym epizodzie (plik jest od razu na dysku)."""

    def __init__(self, nazwa: str, metadane: dict = None, katalog: str = KATALOG_WYNIKÓW):
        os.makedirs(katalog, exist_ok=True)
        self.ścieżka = os.path.join(katalog, nazwa + '.csv')
        self._start = time.perf_counter()
        self._plik = open(self.ścieżka, 'w', newline='', encoding='utf-8')
        self._csv = csv.DictWriter(self._plik, fieldnames=KOLUMNY)
        self._csv.writeheader()

        dane = {'utworzono': datetime.now().isoformat(timespec='seconds')}
        dane.update(metadane or {})
        with open(os.path.join(katalog, nazwa + '.json'), 'w', encoding='utf-8') as f:
            json.dump(dane, f, ensure_ascii=False, indent=2)

    def zapisz(self, epizod, wynik, najlepszy, liczba_pól, kroki=None,
               wygrana=False, epsilon=None, strata=None, powód=None):
        """Jeden wiersz = jedna zakończona gra. Długość węża = wynik + 3."""
        długość = wynik + 3
        self._csv.writerow({
            'epizod': epizod, 'wynik': wynik, 'najlepszy': najlepszy,
            'dlugosc': długość, 'zapelnienie': round(długość / liczba_pól, 4),
            'kroki': '' if kroki is None else kroki, 'wygrana': int(bool(wygrana)),
            'powod_konca': powód or '',
            'epsilon': '' if epsilon is None else round(epsilon, 5),
            'strata': '' if strata is None else round(strata, 6),
            'czas_s': round(time.perf_counter() - self._start, 2),
        })
        self._plik.flush()

    def zamknij(self):
        if not self._plik.closed:
            self._plik.close()
