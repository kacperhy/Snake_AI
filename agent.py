"""
Moduł zawierający implementację agenta DQN oraz bufora doświadczeń.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import QNetwork
import config
from config import (
    ROZMIAR_BUFORA_DOŚWIADCZEŃ, ROZMIAR_UKRYTY, WSPÓŁCZYNNIK_UCZENIA,
    GAMMA, EPSILON_START, EPSILON_MIN, SPADEK_EPSILON, ROZMIAR_PARTII
)


def wybierz_urządzenie(urządzenie=None) -> torch.device:
    """
    Zwraca urządzenie obliczeniowe.

    Args:
        urządzenie: 'cuda', 'cpu' albo None (= według config.UŻYJ_GPU).
    """
    urządzenie = torch.device(urządzenie or ('cuda' if config.UŻYJ_GPU else 'cpu'))
    if urządzenie.type == 'cuda' and not torch.cuda.is_available():
        print("UWAGA: CUDA niedostępna – używam procesora.")
        urządzenie = torch.device('cpu')
    return urządzenie


def typ_danych_dla(urządzenie: torch.device) -> torch.dtype:
    """float16 tylko na karcie i tylko gdy włączone w config."""
    if urządzenie.type == 'cuda' and config.UŻYJ_FLOAT16:
        return torch.float16
    return torch.float32


class BuforDoświadczeń:
    """
    Bufor cykliczny trzymany od razu na urządzeniu obliczeniowym.

    Zamiast kolejki krotek (deque) mamy 5 gotowych tensorów, np. przy
    pojemności 50 000 i stanie z 11 cech: `stany` to tensor 50 000 × 11.
    Losowanie partii to wtedy tylko wybór indeksów na karcie – dane nie są
    przy każdym kroku uczenia pakowane w numpy i kopiowane z RAM na kartę.

    Nowe doświadczenia czekają w małej liście w RAM i trafiają na urządzenie
    jednym kopiowaniem tuż przed losowaniem (zamiast osobno każdy ruch).
    """

    def __init__(self, pojemność, rozmiar_stanu, device, typ_danych):
        self.device, self.typ_danych = device, typ_danych
        self.pojemność = pojemność

        d, t = device, typ_danych
        self.stany = torch.zeros((pojemność, rozmiar_stanu), dtype=t, device=d)
        self.następne_stany = torch.zeros((pojemność, rozmiar_stanu), dtype=t, device=d)
        self.akcje = torch.zeros(pojemność, dtype=torch.long, device=d)
        self.nagrody = torch.zeros(pojemność, dtype=t, device=d)
        self.zakończone = torch.zeros(pojemność, dtype=torch.bool, device=d)

        self.pozycja = 0          # gdzie wpiszemy następne doświadczenie
        self.wypełnienie = 0      # ile miejsc jest już zajętych
        self._oczekujące = []     # nowe doświadczenia jeszcze w RAM

    def dodaj(self, state, action, reward, next_state, done):
        """Dodaje nowe doświadczenie (na urządzenie trafi przy losowaniu)."""
        self._oczekujące.append((state, action, reward, next_state, done))

    def _przenieś_oczekujące(self):
        """Kopiuje wszystkie oczekujące doświadczenia na urządzenie naraz."""
        if not self._oczekujące:
            return
        # Starsze niż ostatnie `pojemność` i tak zostałyby od razu nadpisane
        nowe = self._oczekujące[-self.pojemność:]
        self._oczekujące = []

        stany, akcje, nagrody, następne, zakończone = zip(*nowe)
        n = len(nowe)
        d, t = self.device, self.typ_danych
        idx = torch.arange(self.pozycja, self.pozycja + n, device=d) % self.pojemność

        self.stany[idx] = torch.as_tensor(np.array(stany), dtype=t).to(d)
        self.następne_stany[idx] = torch.as_tensor(np.array(następne), dtype=t).to(d)
        self.akcje[idx] = torch.as_tensor(akcje, dtype=torch.long).to(d)
        self.nagrody[idx] = torch.as_tensor(nagrody, dtype=t).to(d)
        self.zakończone[idx] = torch.as_tensor(zakończone, dtype=torch.bool).to(d)

        self.pozycja = (self.pozycja + n) % self.pojemność
        self.wypełnienie = min(self.wypełnienie + n, self.pojemność)

    def sample(self, rozmiar_partii):
        """
        Losuje partię doświadczeń (z powtórzeniami – standard w DQN).

        Returns:
            tuple tensorów (stany, akcje, nagrody, następne_stany, zakończone)
            już na urządzeniu, albo None gdy w buforze jest za mało danych.
        """
        self._przenieś_oczekujące()
        if self.wypełnienie < rozmiar_partii:
            return None
        idx = torch.randint(0, self.wypełnienie, (rozmiar_partii,), device=self.device)
        return (self.stany[idx], self.akcje[idx], self.nagrody[idx],
                self.następne_stany[idx], self.zakończone[idx])


class DQNAgent:
    """
    Agent używający algorytmu Deep Q-Network (w wariancie Double DQN).

    Atrybuty:
        device (torch.device): Gdzie liczona jest sieć (CPU lub karta).
        pamięć (BuforDoświadczeń): Bufor przechowujący doświadczenia.
        model (QNetwork): Główna sieć neuronowa.
        model_docelowy (QNetwork): Sieć docelowa do stabilizacji uczenia.
    """
    def __init__(self, rozmiar_stanu, rozmiar_akcji, rozmiar_ukryty=ROZMIAR_UKRYTY,
                 współczynnik_uczenia=WSPÓŁCZYNNIK_UCZENIA, urządzenie=None):
        """
        Args:
            urządzenie: 'cuda', 'cpu' albo None (= według config.UŻYJ_GPU).
        """
        self.rozmiar_stanu = rozmiar_stanu
        self.rozmiar_akcji = rozmiar_akcji

        # Parametry uczenia – TAKIE SAME na CPU i GPU, żeby porównanie
        # urządzeń mierzyło tylko szybkość, a nie inne ustawienia uczenia.
        self.gamma = GAMMA
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_MIN
        self.spadek_epsilon = SPADEK_EPSILON
        self.rozmiar_partii = ROZMIAR_PARTII
        self.częstotliwość_aktualizacji = 2          # co ile wywołań ucz_się uczyć
        self.wykonane_kroki = 0
        self.częstotliwość_aktualizacji_docelowej = 1000

        self.device = wybierz_urządzenie(urządzenie)
        self.typ_danych = typ_danych_dla(self.device)

        # Bufor doświadczeń – leży na tym samym urządzeniu co sieć
        self.pamięć = BuforDoświadczeń(ROZMIAR_BUFORA_DOŚWIADCZEŃ, rozmiar_stanu,
                                       self.device, self.typ_danych)

        self._zbuduj_sieci(rozmiar_ukryty, współczynnik_uczenia)

        # Funkcja straty – Huber jest stabilniejsza niż MSE
        self.criterion = nn.SmoothL1Loss()

        print(f"Używam urządzenia: {self.device}")

    def _zbuduj_sieci(self, rozmiar_ukryty, współczynnik_uczenia):
        """Tworzy sieć główną, docelową i optymalizator na bieżącym urządzeniu."""
        self.rozmiar_ukryty = rozmiar_ukryty
        self.model = QNetwork(self.rozmiar_stanu, rozmiar_ukryty,
                              self.rozmiar_akcji).to(self.device, self.typ_danych)
        self.model_docelowy = QNetwork(self.rozmiar_stanu, rozmiar_ukryty,
                                       self.rozmiar_akcji).to(self.device, self.typ_danych)
        self.aktualizuj_model_docelowy()
        self.optimizer = optim.AdamW(self.model.parameters(),
                                     lr=współczynnik_uczenia, weight_decay=1e-5)

    def aktualizuj_model_docelowy(self):
        """Kopiuje wagi sieci głównej do sieci docelowej."""
        self.model_docelowy.load_state_dict(self.model.state_dict())
        self.model_docelowy.eval()  # sieć docelowa nigdy nie jest trenowana

    def zapamiętaj(self, state, action, reward, next_state, done):
        """Zapisuje doświadczenie w buforze pamięci."""
        self.pamięć.dodaj(state, action, reward, next_state, done)

    def _oceń_bez_porzucania(self, stany):
        """
        Wartości Q sieci głównej z wyłączonym dropoutem (tryb eval).

        Dropout ma działać tylko przy obliczaniu gradientu. Przy wyborze akcji
        (gra i cel Double DQN) sieć ma być deterministyczna. Poprzedni tryb
        sieci jest przywracany także po wyjątku.
        """
        był_trening = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                return self.model(stany)
        finally:
            self.model.train(był_trening)

    def pobierz_akcję(self, state):
        """
        Wybiera akcję zgodnie z polityką epsilon-greedy.

        Args:
            state (numpy.ndarray): Stan gry.

        Returns:
            int: Indeks wybranej akcji.
        """
        # Eksploracja - wybór losowej akcji
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.rozmiar_akcji)

        # Eksploatacja - wybór akcji o najwyższej wartości Q
        tensor_stanu = torch.tensor(state, dtype=self.typ_danych).unsqueeze(0).to(self.device)
        return torch.argmax(self._oceń_bez_porzucania(tensor_stanu)).item()

    def pobierz_akcje(self, stany):
        """
        Epsilon-greedy dla wielu gier naraz – jedno zapytanie do sieci
        zamiast osobnego dla każdej gry.

        Args:
            stany (numpy.ndarray): Tablica n × rozmiar_stanu.

        Returns:
            numpy.ndarray: n indeksów akcji.
        """
        n = len(stany)
        akcje = np.random.randint(self.rozmiar_akcji, size=n)
        chciwe = np.random.rand(n) > self.epsilon      # te gry pytają sieć
        if chciwe.any():
            t = torch.as_tensor(stany[chciwe], dtype=self.typ_danych).to(self.device)
            akcje[chciwe] = self._oceń_bez_porzucania(t).argmax(1).cpu().numpy()
        return akcje

    def pobierz_akcje_zachłannie(self, stany):
        """Akcje o największej wartości Q, bez losowania i bez dropoutu (do oceny)."""
        t = torch.as_tensor(np.asarray(stany), dtype=self.typ_danych).to(self.device)
        return self._oceń_bez_porzucania(t).argmax(1).cpu().numpy()

    def ucz_się(self):
        """
        Uczenie na podstawie próbki doświadczeń z pamięci.

        Returns:
            float or None: Wartość straty jeśli uczenie miało miejsce, None w przeciwnym razie.
        """
        self.wykonane_kroki += 1

        # Aktualizacja tylko co kilka kroków dla szybszego treningu
        if self.wykonane_kroki % self.częstotliwość_aktualizacji != 0:
            return None

        partia = self.pamięć.sample(self.rozmiar_partii)
        if partia is None:
            return None  # Za mało doświadczeń
        stany, akcje, nagrody, następne_stany, zakończone = partia

        # Przewidywane wartości Q dla akcji, które faktycznie wykonano
        obecne_q = self.model(stany).gather(1, akcje.unsqueeze(1)).squeeze(1)

        # Double DQN: akcję wybiera sieć główna (bez dropoutu), ocenia ją sieć docelowa
        następne_akcje = self._oceń_bez_porzucania(następne_stany).max(1)[1].unsqueeze(1)
        with torch.no_grad():
            następne_q = self.model_docelowy(następne_stany).gather(1, następne_akcje).squeeze(1)
            docelowe_q = nagrody + self.gamma * następne_q * (~zakończone)

        strata = self.criterion(obecne_q, docelowe_q)

        self.optimizer.zero_grad()
        strata.backward()
        # Przycinanie gradientów dla stabilności
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        if self.wykonane_kroki % self.częstotliwość_aktualizacji_docelowej == 0:
            self.aktualizuj_model_docelowy()

        # Zmniejszanie wartości epsilon w czasie
        if self.epsilon > self.epsilon_min:
            # max(): ε nie spada poniżej minimum (ε = 0 ustawione celowo przy ocenie zostaje)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.spadek_epsilon)

        return strata.item()

    def save(self, file_name='models/dqn_model.pth'):
        """Zapisuje model (wagi, optymalizator, epsilon itd.) do pliku."""
        os.makedirs(os.path.dirname(file_name) or '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'stan_optymalizatora': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'gamma': self.gamma,
            'rozmiar_stanu': self.rozmiar_stanu,
            'rozmiar_akcji': self.rozmiar_akcji,
            'rozmiar_ukryty': self.rozmiar_ukryty,
            'wykonane_kroki': self.wykonane_kroki,
            'device_type': self.device.type,
            'UŻYJ_FLOAT16': self.typ_danych == torch.float16,
        }, file_name)
        print(f"Model został zapisany do {file_name}")

    def wczytaj(self, file_name='models/dqn_model.pth'):
        """
        Wczytuje model z pliku.

        Jeśli plik ma inny rozmiar warstwy ukrytej niż obecny agent (np. po
        zmianie ROZMIAR_UKRYTY w config), sieci są przebudowywane pod plik –
        dzięki temu stare modele dalej się wczytują.

        Returns:
            bool: True jeśli wczytanie się powiodło, False w przeciwnym razie.
        """
        try:
            plik = torch.load(file_name, map_location=self.device)

            if (plik['rozmiar_stanu'], plik['rozmiar_akcji']) != (self.rozmiar_stanu, self.rozmiar_akcji):
                print(f"Niezgodne wymiary modelu: oczekiwano {self.rozmiar_stanu}x{self.rozmiar_akcji}, "
                      f"w pliku {plik['rozmiar_stanu']}x{plik['rozmiar_akcji']}")
                return False

            # Starsze pliki nie zapisywały rozmiaru warstwy ukrytej –
            # wtedy odczytujemy go z kształtu wag pierwszej warstwy.
            wagi = plik['model_state_dict']
            rozmiar_z_pliku = plik.get('rozmiar_ukryty', wagi['fc1.weight'].shape[0])
            if rozmiar_z_pliku != self.rozmiar_ukryty:
                print(f"Model ma warstwę ukrytą {rozmiar_z_pliku} (obecnie {self.rozmiar_ukryty}) "
                      f"– przebudowuję sieć pod plik.")
                self._zbuduj_sieci(rozmiar_z_pliku, self.optimizer.param_groups[0]['lr'])

            # Typ float16/float32 dopasuje się sam
            self.model.load_state_dict(wagi)
            try:
                self.optimizer.load_state_dict(plik['stan_optymalizatora'])
            except (ValueError, KeyError) as e:
                print(f"Nie wczytano stanu optymalizatora ({e}) – startuje od nowa.")
            self.epsilon = plik['epsilon']
            self.gamma = plik['gamma']
            self.wykonane_kroki = plik.get('wykonane_kroki', self.wykonane_kroki)
            self.aktualizuj_model_docelowy()

            print(f"Model został wczytany z {file_name}")
            return True
        except FileNotFoundError:
            print(f"Nie znaleziono pliku {file_name}")
            return False
        except Exception as e:
            print(f"Wystąpił błąd podczas wczytywania modelu: {e}")
            return False
