# archiwum/Testy – skrypty archiwalne

Skrypty w tym folderze pochodzą ze starszej wersji projektu i **nie działają
z aktualnym kodem**. Nie są używane w pracy inżynierskiej ani w rozdziale
z wynikami. Zostawione tylko jako historia wcześniejszych prób.

| Plik | Dlaczego nie działa |
|---|---|
| `badanieNeuronów.py`, `gui.py` | importują `uruchom_epizod` z `training.py` – tej funkcji już nie ma (jest `uruchom_epizody`) |
| `learning-rate-experiment.py`, `quick-learning-rate-test.py` | importują `trenuj_hybrydowo` z `training.py` – tej funkcji już nie ma |
| `reward-shaping-experiment.py` | ma własną kopię mechaniki gry z innymi regułami (kolizja sprawdzana przed zwolnieniem pola ogona, inny limit głodu), więc jego wyniki nie są porównywalne z `snake_game.py` |
| `analyze-results.py`, `Cuda.py` | pomocnicze, nie korzystają z aktualnego API |

Aktualne narzędzia do eksperymentów są w katalogu `badania/`:

- `badania/eksperymenty.py` – trening, ocena DQN i A* z konsoli (zapis do `badania/wyniki/`),
- `badania/wykresy.py` – wykresy i tabele z plików CSV,
- `badania/tests/test_regresja.py` – testy regresji.
