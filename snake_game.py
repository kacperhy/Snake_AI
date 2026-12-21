"""
Moduł zawierający implementację gry Snake.
"""

import random
import numpy as np
from enum import Enum
from config import SZEROKOŚĆ_OKNA, WYSOKOŚĆ_OKNA, ROZMIAR_BLOKU


class Kierunek(Enum):
    """Wartości rosną zgodnie z ruchem wskazówek zegara: +1 = skręt w prawo."""
    PRAWO = 0
    DÓŁ = 1
    LEWO = 2
    GÓRA = 3


# Przesunięcie (dx, dy) w kratkach dla każdego kierunku, indeksowane Kierunek.value
_PRZESUNIĘCIE = [(1, 0), (0, 1), (-1, 0), (0, -1)]


class UproszczonySnake:
    """Gra Snake bez interfejsu graficznego, zoptymalizowana pod kątem szybkości.

    Współrzędne są w pikselach (wielokrotności rozmiar_bloku).
    Akcje są względne: 0 = prosto, 1 = skręt w prawo, 2 = skręt w lewo.
    """
    def __init__(self, szerokość=SZEROKOŚĆ_OKNA, wysokość=WYSOKOŚĆ_OKNA, rozmiar_bloku=ROZMIAR_BLOKU,
                 rng=None):
        """
        Args:
            rng (random.Random): Własny generator do losowania pożywienia.
                Gry z osobnymi generatorami o tych samych ziarnach przebiegają
                identycznie niezależnie od innych gier. Domyślnie wspólny
                moduł `random` (trening w GUI).
        """
        kolumny, wiersze = szerokość // rozmiar_bloku, wysokość // rozmiar_bloku
        if kolumny < 4 or wiersze < 1:
            # Wąż startuje w środkowej kolumnie i zajmuje dwie kolumny na lewo
            # od głowy, więc potrzeba co najmniej 4 kolumn (i wolnego pola na pożywienie).
            raise ValueError(f'Plansza {kolumny}x{wiersze} jest za mała (min. 4 kolumny).')
        # random._inst to generator, z którego korzystają funkcje modułu random
        self.rng = rng if rng is not None else random._inst
        self.szerokość = szerokość
        self.wysokość = wysokość
        self.rozmiar_bloku = rozmiar_bloku
        self.max_x = (szerokość // rozmiar_bloku) - 1
        self.max_y = (wysokość // rozmiar_bloku) - 1
        self.liczba_pól = (self.max_x + 1) * (self.max_y + 1)
        self.reset()

    def reset(self):
        """Wąż o długości 3 na środku planszy, skierowany w prawo."""
        b = self.rozmiar_bloku
        self.Kierunek = Kierunek.PRAWO
        self.głowa = [self.szerokość // (2 * b) * b, self.wysokość // (2 * b) * b]
        self.snake = [self.głowa.copy(),
                      [self.głowa[0] - b, self.głowa[1]],
                      [self.głowa[0] - 2 * b, self.głowa[1]]]
        self.wynik = 0
        self.wygrana = False
        self.powód_końca = None   # 'kolizja', 'głód' albo 'wygrana' po końcu gry
        self._umieść_jedzenie()
        self.iteracja_klatki = 0
        self.kroki_bez_jedzenia = 0
        return self._pobierz_stan()

    def _umieść_jedzenie(self):
        """Losowe pole planszy, które nie jest zajęte przez węża."""
        while True:
            self.jedzenie = [self.rng.randint(0, self.max_x) * self.rozmiar_bloku,
                             self.rng.randint(0, self.max_y) * self.rozmiar_bloku]
            if self.jedzenie not in self.snake:
                break

    def akcja_do(self, cel: Kierunek) -> int:
        """Akcja, która skręca węża w kierunek bezwzględny `cel` (zawrót = prosto)."""
        return {1: 1, 3: 2}.get((cel.value - self.Kierunek.value) % 4, 0)

    def _pobierz_stan(self):
        """
        Wektor 11 cech (0/1):
          [0-2]  kolizja tuż przed głową / po prawej / po lewej,
          [3-6]  kierunek ruchu: lewo, prawo, góra, dół,
          [7-10] jedzenie: po lewej, po prawej, wyżej, niżej niż głowa.
        """
        gx, gy = self.snake[0]
        b, k = self.rozmiar_bloku, self.Kierunek.value

        def zagrożenie(obrót):
            dx, dy = _PRZESUNIĘCIE[(k + obrót) % 4]
            return self._czy_ruch_kolizyjny([gx + dx * b, gy + dy * b])

        fx, fy = self.jedzenie
        return np.array([
            zagrożenie(0), zagrożenie(1), zagrożenie(-1),
            self.Kierunek == Kierunek.LEWO, self.Kierunek == Kierunek.PRAWO,
            self.Kierunek == Kierunek.GÓRA, self.Kierunek == Kierunek.DÓŁ,
            fx < gx, fx > gx, fy < gy, fy > gy,
        ], dtype=np.float32)

    def _czy_ruch_kolizyjny(self, punkt):
        """
        Czy wejście głową na `punkt` w NASTĘPNYM ruchu zakończy grę zderzeniem.

        Te same reguły co w krok(): ogon zwalnia swoje pole w tym samym ruchu,
        chyba że wąż właśnie zjada pożywienie (wtedy ogon zostaje na miejscu).
        """
        if not (0 <= punkt[0] < self.szerokość and 0 <= punkt[1] < self.wysokość):
            return True
        ciało = self.snake if punkt == self.jedzenie else self.snake[:-1]
        return punkt in ciało

    def _czy_kolizja(self, point=None):
        """Czy punkt (domyślnie głowa) leży poza planszą lub na ciele węża."""
        if point is None:
            point = self.snake[0]
        return (not (0 <= point[0] < self.szerokość and 0 <= point[1] < self.wysokość)
                or point in self.snake[1:])

    def krok(self, akcja):
        """
        Wykonuje jeden ruch.

        Returns:
            tuple: (nowy stan, nagroda, czy koniec gry, wynik)
        """
        self.iteracja_klatki += 1
        self.kroki_bez_jedzenia += 1

        # 0 = prosto, 1 = obrót w prawo (+1), 2 = obrót w lewo (−1)
        obrót = {0: 0, 1: 1}.get(akcja, -1)
        self.Kierunek = Kierunek((self.Kierunek.value + obrót) % 4)

        dx, dy = _PRZESUNIĘCIE[self.Kierunek.value]
        b = self.rozmiar_bloku
        self.głowa = [self.snake[0][0] + dx * b, self.snake[0][1] + dy * b]
        self.snake.insert(0, self.głowa.copy())

        # Ogon odsuwa się w tym samym ruchu – usuwamy go przed sprawdzeniem kolizji
        zjada = self.głowa == self.jedzenie
        ogon = None if zjada else self.snake.pop()

        if self._czy_kolizja():
            # Cofamy ruch – wąż zostaje tam, gdzie był tuż przed uderzeniem
            self.snake.pop(0)
            if ogon is not None:
                self.snake.append(ogon)
            self.głowa = self.snake[0]
            self.powód_końca = 'kolizja'
            return self._pobierz_stan(), -10, True, self.wynik

        # Limit ruchów bez jedzenia – zapobiega krążeniu w kółko. Sprawdzany tylko
        # w ruchu BEZ jedzenia: ruch, w którym wąż zjada pożywienie, zawsze się
        # liczy (punkt + wyzerowanie licznika), nawet gdy licznik był na granicy.
        limit = (50 if len(self.snake) > 10 else 100) * len(self.snake)
        if not zjada and self.kroki_bez_jedzenia > limit:
            self.powód_końca = 'głód'
            return self._pobierz_stan(), -10, True, self.wynik

        if zjada:
            self.wynik += 1
            self.kroki_bez_jedzenia = 0
            if len(self.snake) == self.liczba_pól:      # plansza pełna – wygrana
                self.wygrana = True
                self.powód_końca = 'wygrana'
                return self._pobierz_stan(), 10, True, self.wynik
            self._umieść_jedzenie()
            return self._pobierz_stan(), 10, False, self.wynik

        # Mała nagroda za zbliżenie się do jedzenia, mała kara za oddalenie
        def odl(p):
            return abs(p[0] - self.jedzenie[0]) + abs(p[1] - self.jedzenie[1])
        poprz, obecna = odl(self.snake[1]), odl(self.głowa)
        nagroda = 0.1 if obecna < poprz else -0.1 if obecna > poprz else 0
        return self._pobierz_stan(), nagroda, False, self.wynik
