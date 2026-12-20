"""
Moduł zawierający implementację modelu sieciowego dla agenta DQN.

Sieć przyjmuje wektor opisujący stan gry Snake i zwraca wartość Q
(przewidywaną sumę przyszłych nagród) dla każdej możliwej akcji.
Agent wybiera akcję o największej wartości Q.
"""

import torch
import torch.nn as nn                # warstwy sieci (Linear, Dropout) i klasa bazowa Module
import torch.nn.functional as F      # funkcje aktywacji bez własnych parametrów (leaky_relu)


class QNetwork(nn.Module):
    """
    Implementacja sieci neuronowej dla Deep Q-Network.

    Architektura (w pełni połączona, 4 warstwy):
        wejście -> ukryta -> ukryta -> ukryta/2 -> wyjście (wartości Q akcji)

    Atrybuty:
        rozmiar_wejścia (int): Rozmiar wektora wejściowego.
        rozmiar_ukryty (int): Liczba neuronów w warstwie ukrytej.
        rozmiar_wyjścia (int): Liczba możliwych akcji.
    """
    def __init__(self, rozmiar_wejścia, rozmiar_ukryty, rozmiar_wyjścia):
        # Inicjalizacja klasy bazowej nn.Module (rejestracja parametrów, .to(device), .train()/.eval())
        super(QNetwork, self).__init__()

        # fc1: stan gry -> pierwsza warstwa ukryta
        self.fc1 = nn.Linear(rozmiar_wejścia, rozmiar_ukryty)
        # Dropout: w trybie treningu losowo zeruje 20% neuronów, co ogranicza przeuczenie.
        # W trybie model.eval() jest automatycznie wyłączany.
        self.dropout1 = nn.Dropout(0.2)
        # fc2: druga warstwa ukryta tej samej szerokości
        self.fc2 = nn.Linear(rozmiar_ukryty, rozmiar_ukryty)
        self.dropout2 = nn.Dropout(0.2)
        # fc3: zwężenie do połowy szerokości (lejek przed wyjściem)
        self.fc3 = nn.Linear(rozmiar_ukryty, rozmiar_ukryty // 2)
        # fc4: warstwa wyjściowa, jedna wartość Q na akcję (bez aktywacji, bo Q może być ujemne)
        self.fc4 = nn.Linear(rozmiar_ukryty // 2, rozmiar_wyjścia)

        # Inicjalizacja wag:
        # Kaiming (He) jest dobrana do aktywacji typu ReLU, utrzymuje stabilną wariancję sygnału
        # między warstwami, przez co gradienty nie zanikają ani nie eksplodują na starcie.
        torch.nn.init.kaiming_uniform_(self.fc1.weight)
        torch.nn.init.kaiming_uniform_(self.fc2.weight)
        torch.nn.init.kaiming_uniform_(self.fc3.weight)
        # Xavier (Glorot) dla warstwy wyjściowej, która jest liniowa (bez ReLU)
        torch.nn.init.xavier_uniform_(self.fc4.weight)

    def forward(self, x):
        """
        Przepuszczenie danych przez sieć neuronową.

        Args:
            x (Tensor): Tensor wejściowy reprezentujący stan gry,
                kształt [rozmiar_wejścia] lub [batch, rozmiar_wejścia].

        Returns:
            Tensor: Wartości Q dla każdej akcji, kształt [batch, rozmiar_wyjścia].
        """
        # Warstwy Linear oczekują wymiaru wsadu (batch).
        # Pojedynczy stan [n] zamieniamy na wsad jednoelementowy [1, n].
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # Leaky ReLU: jak ReLU, ale dla x < 0 przepuszcza mały gradient (0.01·x),
        # dzięki czemu neurony nie „umierają” na stałe.
        x = F.leaky_relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.leaky_relu(self.fc2(x))
        x = self.dropout2(x)
        x = F.leaky_relu(self.fc3(x))
        # Surowe wartości Q (bez softmax/aktywacji): to oszacowania nagród, nie prawdopodobieństwa
        return self.fc4(x)
