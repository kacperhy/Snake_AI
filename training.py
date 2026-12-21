"""
Moduł zbierający doświadczenia: rozgrywa wiele gier jednocześnie.
"""

import random

import numpy as np
from snake_game import UproszczonySnake

# Przyczyny końca gry zapisywane w wynikach:
#   'kolizja', 'głód', 'wygrana' – koniec według reguł gry (snake_game.py),
#   'limit_kroków' – gra ucięta z zewnątrz po maks_kroków ruchach,
#   'przerwana'    – trening zatrzymany, zanim gra się skończyła.
# Gier 'przerwana' nie wlicza się do epizodów, rekordów ani pliku CSV.


def uruchom_epizody(agent, parametry_gry, liczba_gier, maks_kroków=10000, stop_ev=None,
                    ziarna=None):
    """
    Rozgrywa kilka gier jednocześnie. W każdym kroku stany wszystkich
    trwających gier idą do sieci JEDNYM zapytaniem (agent.pobierz_akcje),
    zamiast osobnego zapytania na każdą grę – to tu karta graficzna
    zaczyna się opłacać.

    Przykład: 32 gry × 100 ruchów = 3200 decyzji. Po jednej grze naraz to
    3200 zapytań do sieci; tutaj ~100 zapytań po 32 stany.

    Args:
        agent (DQNAgent): Agent podejmujący decyzje.
        parametry_gry (dict): Parametry do inicjalizacji gry.
        liczba_gier (int): Ile gier toczy się równolegle.
        maks_kroków (int): Limit ruchów jednej gry.
        stop_ev (threading.Event): Opcjonalnie – przerwanie z zewnątrz.
        ziarna (list[int]): Opcjonalnie – ziarno generatora pożywienia dla
            każdej gry. Bez nich gry losują ze wspólnego modułu `random`.

    Returns:
        tuple: (doświadczenia ze wszystkich gier, lista słowników – po jednym
        na grę – z kluczami 'wynik', 'kroki', 'wygrana', 'powód').
    """
    if liczba_gier < 1 or maks_kroków < 1:
        raise ValueError('liczba_gier i maks_kroków muszą być dodatnie')

    if ziarna is not None and len(ziarna) != liczba_gier:
        raise ValueError('liczba ziaren musi być równa liczbie gier')
    gry = [UproszczonySnake(**parametry_gry,
                            rng=None if ziarna is None else random.Random(ziarna[i]))
           for i in range(liczba_gier)]
    stany = [g._pobierz_stan() for g in gry]   # konstruktor już wykonał reset()
    kroki = [0] * liczba_gier
    wyniki = [0] * liczba_gier
    powody = [None] * liczba_gier
    aktywne = list(range(liczba_gier))
    doświadczenia = []

    while aktywne and not (stop_ev and stop_ev.is_set()):
        akcje = agent.pobierz_akcje(np.stack([stany[i] for i in aktywne]))
        nadal = []
        for i, akcja in zip(aktywne, akcje):
            akcja = int(akcja)
            następny_stan, nagroda, zakończone, wyniki[i] = gry[i].krok(akcja)
            # Ucięcie limitem kroków nie jest końcem według reguł gry, więc
            # przejście zostaje zapisane jako niekońcowe (cel TD dalej szacuje
            # wartość następnego stanu).
            doświadczenia.append((stany[i], akcja, nagroda, następny_stan, zakończone))
            stany[i] = następny_stan
            kroki[i] += 1
            if zakończone:
                powody[i] = gry[i].powód_końca
            elif kroki[i] >= maks_kroków:
                powody[i] = 'limit_kroków'
            else:
                nadal.append(i)
        aktywne = nadal

    for i in aktywne:            # zostały tylko po zatrzymaniu z zewnątrz
        powody[i] = 'przerwana'

    return doświadczenia, [
        {'wynik': wyniki[i], 'kroki': kroki[i], 'wygrana': gry[i].wygrana, 'powód': powody[i]}
        for i in range(liczba_gier)]


def ukończone(gry):
    """Gry, które można liczyć jako epizody (bez przerwanych)."""
    return [g for g in gry if g['powód'] != 'przerwana']
