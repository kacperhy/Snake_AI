"""
Moduł zapisujący przebieg treningu i testów do plików CSV.

Każde uruchomienie tworzy w katalogu `badania/wyniki/` dwa pliki:
  - <nazwa>.csv  – jeden wiersz na epizod (grę),
  - <nazwa>.json – ustawienia, z którymi uruchomiono trening (do opisu w pracy).

Pliki CSV czyta skrypt `wykresy.py`, który rysuje z nich wykresy.
"""

import csv
import json
import os
import subprocess
import time
import uuid
from datetime import datetime

import config

KATALOG_WYNIKÓW = os.path.join(config.KATALOG_BADAŃ, 'wyniki')

KOLUMNY = ['epizod', 'wynik', 'najlepszy', 'dlugosc', 'zapelnienie',
           'kroki', 'wygrana', 'powod_konca', 'epsilon', 'strata', 'czas_s']


def nazwa_przebiegu(baza: str, tryb: str, siatka: int) -> str:
    """
    Identyfikator przebiegu, wspólny dla CSV, JSON i plików modeli,
    np. 'snake_model_dqn_10x10_2026-12-20_21-30-05_3f9a1c'.

    Losowa końcówka (niezależna od generatorów gry) rozróżnia dwa
    uruchomienia rozpoczęte w tej samej sekundzie.
    """
    znacznik = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    return f'{baza}_{tryb}_{siatka}x{siatka}_{znacznik}_{uuid.uuid4().hex[:6]}'


_otwarte = []   # dzienniki jeszcze niezamknięte (do zamknięcia po błędzie)


def zamknij_otwarte(powód: str):
    """Zamyka wszystkie niezamknięte dzienniki, zapisując w JSON przyczynę."""
    for d in list(_otwarte):
        d.zamknij(powód)


def wersja_kodu() -> dict:
    """Commit Git, z którego uruchomiono program (i czy były niezapisane zmiany)."""
    try:
        katalog = os.path.dirname(os.path.abspath(__file__))
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=katalog,
                                capture_output=True, text=True, timeout=5).stdout.strip()
        zmiany = subprocess.run(['git', 'status', '--porcelain', '--', '*.py'], cwd=katalog,
                                capture_output=True, text=True, timeout=5).stdout.strip()
        return {'commit': commit or None, 'niezatwierdzone_zmiany_py': bool(zmiany)}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None}


def ustawienia_z_config() -> dict:
    """Hiperparametry z config.py – zapisywane razem z wynikami."""
    klucze = ['ROZMIAR_BUFORA_DOŚWIADCZEŃ', 'ROZMIAR_UKRYTY', 'WSPÓŁCZYNNIK_UCZENIA',
              'ROZMIAR_PARTII', 'GAMMA', 'EPSILON_START', 'EPSILON_MIN',
              'SPADEK_EPSILON', 'ITERACJE_UCZENIA', 'RANDOM_SEED']
    return {**{k: getattr(config, k) for k in klucze if hasattr(config, k)}, **wersja_kodu()}


class Dziennik:
    """Zapisuje wiersz po każdym epizodzie (plik jest od razu na dysku)."""

    def __init__(self, nazwa: str, metadane: dict = None, katalog: str = None):
        katalog = katalog or KATALOG_WYNIKÓW
        os.makedirs(katalog, exist_ok=True)
        self.ścieżka = os.path.join(katalog, nazwa + '.csv')
        self._start = time.perf_counter()
        self._plik = open(self.ścieżka, 'w', newline='', encoding='utf-8')
        self._csv = csv.DictWriter(self._plik, fieldnames=KOLUMNY)
        self._csv.writeheader()

        self.nazwa = nazwa
        self._ścieżka_json = os.path.join(katalog, nazwa + '.json')
        self._metadane = {'utworzono': datetime.now().isoformat(timespec='seconds')}
        self._metadane.update(metadane or {})
        self._zapisz_json()
        self._wiersze = 0
        _otwarte.append(self)

    def _zapisz_json(self):
        with open(self._ścieżka_json, 'w', encoding='utf-8') as f:
            json.dump(self._metadane, f, ensure_ascii=False, indent=2)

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
        self._wiersze += 1

    def zamknij(self, powód_zatrzymania='zakończony', **dodatkowe):
        """Zamyka CSV i dopisuje do JSON, ile epizodów faktycznie zapisano i dlaczego skończono."""
        if self in _otwarte:
            _otwarte.remove(self)
        if not self._plik.closed:
            self._plik.close()
            self._metadane.update({
                'zakonczono': datetime.now().isoformat(timespec='seconds'),
                'epizody_zapisane': self._wiersze,
                'powod_zatrzymania': powód_zatrzymania, **dodatkowe})
            self._zapisz_json()
