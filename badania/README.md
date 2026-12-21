# badania/ – eksperymenty, testy i dane

Aplikacja (GUI, agent, gra, planer) leży w katalogu głównym i uruchamia się ją
przez `python main.py`. Tutaj jest wszystko, co służy do badań do pracy:

| Ścieżka | Zawartość |
|---|---|
| `eksperymenty.py` | trening i ocena DQN oraz planera A* z konsoli |
| `wykresy.py` | wykresy (PDF/PNG) i tabele LaTeX z plików CSV → `wykresy/` |
| `benchmark_gpu.py` | pomiar szybkości CPU/GPU |
| `tests/` | testy regresji |
| `models/` | zapisane wagi sieci (także z GUI) |
| `wyniki/` | dzienniki CSV + JSON z treningów i ocen (także z GUI) |
| `archiwum/` | stare skrypty, dokumentacja i wyniki z wcześniejszych wersji projektu |

Polecenia uruchamia się z katalogu głównego repozytorium, np.:

```
python badania/tests/test_regresja.py
python badania/eksperymenty.py dqn --epizody 2000 --siatka 10 --nazwa dqn_bazowy
python badania/eksperymenty.py astar --gry 100 --siatka 10
python badania/wykresy.py trening badania/wyniki/<plik>.csv
```

Ścieżki do `models/`, `wyniki/` i `wykresy/` są ustawione w `config.py`,
`dziennik.py` i `wykresy.py` względem położenia plików, więc programy działają
niezależnie od bieżącego katalogu.
