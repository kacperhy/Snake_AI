"""
GUI dla Snake AI.
Każdy algorytm to osobna zakładka (DQN, A*, Gracz).
"""

import tkinter as tk
from tkinter import ttk
import threading
import queue
import os
import time
import math
import platform
import subprocess
import numpy as np
import torch

from snake_game import UproszczonySnake, Kierunek
from agent import DQNAgent
from training import uruchom_epizody, ukończone
from astar import wybierz_akcję as astar_akcja
from dziennik import Dziennik, nazwa_przebiegu, ustawienia_z_config
import config
from config import (
    SZEROKOŚĆ_OKNA, WYSOKOŚĆ_OKNA, ROZMIAR_BLOKU,
    ROZMIAR_UKRYTY, KATALOG_MODELI, ITERACJE_UCZENIA,
)

# Początkowy rozmiar canvasu (potem i tak dopasowuje się do okna)
CW = SZEROKOŚĆ_OKNA * 2
CH = WYSOKOŚĆ_OKNA * 2

FONT = 'Segoe UI'

# Paleta kolorów (hex – dla tkinter)
C = {
    'bg':      '#0b0b14',
    'panel':   '#131320',
    'panel2':  '#1a1a2a',
    'border':  '#2c2c42',
    'accent':  '#00d264',
    'accent2': '#3c91ff',
    'accent3': '#ffa528',
    'danger':  '#c33232',
    'text':    '#dadae4',
    'text2':   '#87879e',
    'text3':   '#4c4c66',
    'btn':     '#202034',
    'btn_h':   '#32324c',
    'grn':     '#009444',
    'grn_h':   '#00b054',
    'blue':    '#2662c3',
    'blue_h':  '#3878d9',
    'stop':    '#962626',
    'stop_h':  '#be3232',
    'snake_h': '#00e66c',
    'snake_b': '#00b654',
    'snake_i': '#009644',
    'food':    '#e13737',
    'food_i':  '#ff6e48',
    'grid':    '#101018',
    'gridl':   '#151523',
    'gline':   '#00d264',
    'gavg':    '#3c91ff',
    'gbg':     '#0d0d17',
}


# ══════════════════════════════════════════════════════════════════════
# Wykrywanie sprzętu
# ══════════════════════════════════════════════════════════════════════

def _nazwa_procesora() -> str:
    """Pełna nazwa procesora, np. 'AMD Ryzen 7 5800H with Radeon Graphics'."""
    system = platform.system()
    try:
        if system == 'Windows':
            import winreg
            klucz = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                   r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(klucz, 'ProcessorNameString')[0].strip()
        if system == 'Linux':
            with open('/proc/cpuinfo', encoding='utf-8') as f:
                for linia in f:
                    if linia.startswith('model name'):
                        return linia.split(':', 1)[1].strip()
        if system == 'Darwin':
            return subprocess.check_output(
                ['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    except Exception:
        pass
    return platform.processor() or 'nieznany procesor'


def wykryj_sprzęt() -> dict:
    """Zwraca {'cpu': opis procesora, 'gpu': opis karty lub None}."""
    n = os.cpu_count() or 0
    # polska odmiana: 2–4, 22–24… → „wątki”, reszta (5–21, 25…) → „wątków”
    słowo = 'wątki' if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else 'wątków'
    cpu = f'{_nazwa_procesora()} ({n} {słowo})'
    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = f'{p.name} ({p.total_memory / 1024**3:.0f} GB VRAM)'
    return {'cpu': cpu, 'gpu': gpu}


# ══════════════════════════════════════════════════════════════════════
# Małe klocki interfejsu
# ══════════════════════════════════════════════════════════════════════

def _etykieta(parent, tekst='', fg=C['text2'], rozmiar=9, **kw):
    return tk.Label(parent, text=tekst, bg=C['panel'], fg=fg, font=(FONT, rozmiar), **kw)


def _opis(parent, tekst):
    """Szary, drobny tekst objaśniający (zawijany)."""
    return _etykieta(parent, tekst, C['text3'], 8, justify='left', wraplength=380)


def _ramka(parent, tytuł):
    ramka = tk.LabelFrame(parent, text=f' {tytuł} ', bg=C['panel'], fg=C['text2'],
                          font=(FONT, 9), relief='groove')
    ramka.pack(fill='x', padx=10, pady=(6, 2))
    return ramka


def _przycisk(parent, tekst, cmd, bg, bg_h):
    # takefocus=0 – Spacja w trybie Gracz nie „klika” przycisków
    return tk.Button(parent, text=tekst, command=cmd, bg=bg, fg=C['text'],
                     relief='flat', font=(FONT, 10), pady=5,
                     activebackground=bg_h, activeforeground='#ffffff',
                     cursor='hand2', disabledforeground=C['text3'], takefocus=0)


class Podpowiedź:
    """Dymek z opisem, który pojawia się po najechaniu myszką na widżet."""

    def __init__(self, widget, tekst: str):
        self.w, self.tekst, self.okno = widget, tekst, None
        widget.bind('<Enter>', self._pokaż, add='+')
        widget.bind('<Leave>', self._ukryj, add='+')
        widget.bind('<ButtonPress>', self._ukryj, add='+')

    def _pokaż(self, _e=None):
        if self.okno:
            return
        x = self.w.winfo_rootx() + 10
        y = self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.okno = tk.Toplevel(self.w)
        self.okno.wm_overrideredirect(True)        # bez ramki okna
        self.okno.wm_geometry(f'+{x}+{y}')
        tk.Label(self.okno, text=self.tekst, justify='left',
                 bg='#26263a', fg=C['text'], font=(FONT, 9),
                 relief='solid', borderwidth=1, wraplength=320,
                 padx=8, pady=5).pack()

    def _ukryj(self, _e=None):
        if self.okno:
            self.okno.destroy()
            self.okno = None


class Stepper:
    """Wiersz 'etykieta  −  wartość  +' wybierający jedną z listy opcji.

    Zajmuje kolumny 0–3 wiersza `row`; opcjonalny opis trafia do wiersza row+1.
    """

    def __init__(self, parent, row, etykieta, opcje, indeks, fmt=str,
                 opis='', przy_zmianie=None, cyklicznie=False):
        self.opcje, self.i, self.fmt = opcje, indeks, fmt
        self.przy_zmianie, self.cyklicznie = przy_zmianie, cyklicznie
        self.var = tk.StringVar(value=fmt(self.wartość))

        _etykieta(parent, etykieta).grid(row=row, column=0, sticky='w', padx=(4, 8),
                                         pady=(3, 0) if opis else 3)
        if opis:
            _opis(parent, opis).grid(row=row + 1, column=0, columnspan=4,
                                     sticky='w', padx=4, pady=(0, 4))
        for kolumna, znak, krok, odstęp in ((1, '−', -1, (0, 2)), (3, '+', 1, (2, 0))):
            tk.Button(parent, text=znak, command=lambda k=krok: self._zmień(k),
                      bg=C['btn'], fg=C['text'], relief='flat', font=(FONT, 10, 'bold'),
                      width=2, takefocus=0, cursor='hand2').grid(
                row=row, column=kolumna, padx=odstęp)
        tk.Label(parent, textvariable=self.var, bg=C['panel2'], fg=C['accent'],
                 font=(FONT, 10, 'bold'), width=6, anchor='center').grid(
            row=row, column=2, padx=2)

    @property
    def wartość(self):
        return self.opcje[self.i]

    def _zmień(self, krok):
        if self.cyklicznie:
            self.i = (self.i + krok) % len(self.opcje)
        else:
            self.i = min(max(0, self.i + krok), len(self.opcje) - 1)
        self.var.set(self.fmt(self.wartość))
        if self.przy_zmianie:
            self.przy_zmianie(self.wartość)


def _ms(v):
    return f'{v} ms'


def _siatka(n):
    return f'{n}×{n}'


# ══════════════════════════════════════════════════════════════════════
# GameCanvas – podgląd gry
# ══════════════════════════════════════════════════════════════════════

class GameCanvas(tk.Frame):
    """Rysuje stan gry Snake na tk.Canvas; plansza skaluje się z oknem."""

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C['panel'], **kw)
        self.canvas = tk.Canvas(self, width=CW, height=CH, bg=C['bg'],
                                highlightthickness=1, highlightbackground=C['border'])
        self.canvas.pack(padx=2, pady=2, fill='both', expand=True)
        self._grid_n = 8                   # komórek na bok
        self._cw, self._ch = CW, CH        # aktualny rozmiar canvasu
        self._last_gs, self._last_tick = None, 0
        self._przerysuj_tło()
        self.canvas.bind('<Configure>', self._on_resize)

    def _on_resize(self, e):
        """Okno zmieniło rozmiar – przeskaluj planszę i narysuj ją od nowa."""
        if (e.width, e.height) == (self._cw, self._ch):
            return
        self._cw, self._ch = e.width, e.height
        self._przerysuj_tło()
        if self._last_gs is not None:
            self.update_state(self._last_gs, self._last_tick)

    def set_grid(self, grid_n: int):
        self._grid_n = grid_n
        self._przerysuj_tło()

    def _przerysuj_tło(self):
        """Przelicza rozmiar kratki i środek planszy, rysuje pustą siatkę."""
        n = self._grid_n
        db = self._disp_block = max(4, min(self._cw, self._ch) // n)
        area = db * n
        ox = self._ox = (self._cw - area) // 2
        oy = self._oy = (self._ch - area) // 2
        self.canvas.delete('all')
        self.canvas.create_rectangle(ox, oy, ox + area, oy + area, fill=C['grid'], outline='')
        for i in range(n + 1):
            self.canvas.create_line(ox + i*db, oy, ox + i*db, oy + area, fill=C['gridl'])
            self.canvas.create_line(ox, oy + i*db, ox + area, oy + i*db, fill=C['gridl'])

    def _kwadrat(self, x1, y1, bok, kolor):
        self.canvas.create_rectangle(x1, y1, x1 + bok, y1 + bok,
                                     fill=kolor, outline='', tags='dyn')

    def update_state(self, gs, tick: int = 0):
        """
        gs = {'snake': [[px,py],...], 'food': [px,py], 'score': int,
              'path': [(col,row),...] | None, 'won': bool, 'overlay': [str] | None}
        px/py to współrzędne pikselowe z UproszczonySnake (wielokrotności ROZMIAR_BLOKU).
        """
        self.canvas.delete('dyn')
        self._last_gs, self._last_tick = gs, tick
        if gs is None:
            return

        db, gb = self._disp_block, ROZMIAR_BLOKU
        ox, oy = self._ox, self._oy

        # Ścieżka A* (komórki pośrednie – bez głowy i jedzenia)
        path = gs.get('path')
        if path and len(path) > 2:
            r = max(2, db * 3 // 10)
            for col, row in path[1:-1]:
                cx, cy = ox + col * db + db // 2, oy + row * db + db // 2
                self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                        fill='#1a4a70', outline='', tags='dyn')

        # Wąż: zewnętrzny kwadrat + jaśniejsze/ciemniejsze wnętrze
        pad = max(2, db // 10)
        for i, (px, py) in enumerate(gs['snake']):
            x1, y1 = ox + px // gb * db, oy + py // gb * db
            self._kwadrat(x1, y1, db, C['snake_h'] if i == 0 else C['snake_b'])
            self._kwadrat(x1 + pad, y1 + pad, db - 2 * pad,
                          '#00af54' if i == 0 else C['snake_i'])
        self._draw_face(gs['snake'], ox, oy, db, gb, tick)

        # Jedzenie z pulsowaniem (po wygranej plansza jest pełna – brak jedzenia)
        if not gs.get('won'):
            x1, y1 = ox + gs['food'][0] // gb * db, oy + gs['food'][1] // gb * db
            p2 = max(2, db // 5) + int(abs(math.sin(tick * 0.1)) * max(1, db // 8))
            self._kwadrat(x1, y1, db, C['food'])
            self._kwadrat(x1 + p2, y1 + p2, db - 2 * p2, C['food_i'])

        # Komunikat na planszy (pauza / koniec gry / wygrana)
        overlay = gs.get('overlay') or (['WYGRANA!'] if gs.get('won') else None)
        if overlay:
            self._draw_overlay(overlay)

    def _draw_face(self, snake, ox, oy, db, gb, tick):
        """Oczy i język na głowie, obrócone w stronę ruchu."""
        hx, hy = snake[0][0] // gb, snake[0][1] // gb
        dx, dy = hx - snake[1][0] // gb, hy - snake[1][1] // gb   # (1,0)=prawo itd.
        cx = ox + hx * db + db / 2           # środek głowy w pikselach
        cy = oy + hy * db + db / 2
        px, py = -dy, dx                     # kierunek "na boki"

        # Oczy: białko + źrenica patrząca do przodu
        r = db * 0.13
        r2 = r * 0.55
        for strona in (-1, 1):
            ex = cx + dx * db * 0.15 + px * strona * db * 0.22
            ey = cy + dy * db * 0.15 + py * strona * db * 0.22
            self.canvas.create_oval(ex - r, ey - r, ex + r, ey + r,
                                    fill='white', outline='', tags='dyn')
            zx, zy = ex + dx * r * 0.35, ey + dy * r * 0.35
            self.canvas.create_oval(zx - r2, zy - r2, zx + r2, zy + r2,
                                    fill='black', outline='', tags='dyn')

        # Język – miga (widoczny przez pół sekundy co sekundę)
        if (tick // 15) % 2 == 0:
            tx, ty = cx + dx * db * 0.5, cy + dy * db * 0.5
            self.canvas.create_line(tx, ty, tx + dx * db * 0.25, ty + dy * db * 0.25,
                                    fill='#ff3355', width=max(2, int(db * 0.06)), tags='dyn')

    def _draw_overlay(self, lines: list):
        """Półprzezroczysty pas z tekstem; pierwsza linia duża."""
        h = 40 + 28 * len(lines)
        y0 = self._ch // 2 - h // 2
        self.canvas.create_rectangle(0, y0, self._cw, y0 + h, fill='#000000',
                                     stipple='gray50', outline='', tags='dyn')
        cy = y0 + 34
        for i, line in enumerate(lines):
            font = (FONT, 28, 'bold') if i == 0 else (FONT, 12)
            self.canvas.create_text(self._cw // 2, cy, text=line, fill='#ffffff',
                                    font=font, tags='dyn')
            cy += 40 if i == 0 else 26

    def show_message(self, lines: list, color: str = C['text3']):
        self.canvas.delete('dyn')
        cy = self._ch // 2 - len(lines) * 15
        for line in lines:
            self.canvas.create_text(self._cw // 2, cy, text=line,
                                    fill=color if line else C['text3'],
                                    font=(FONT, 13 if line else 8), tags='dyn')
            cy += 28


# ══════════════════════════════════════════════════════════════════════
# StatsGraph – wykres live na tk.Canvas
# ══════════════════════════════════════════════════════════════════════

class StatsGraph(tk.Canvas):
    """Wykres wyników: linia surowa (zielona) + średnia ruchoma 20 ep (niebieska)."""

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C['gbg'], highlightthickness=1,
                         highlightbackground=C['border'], **kw)
        self.data: list = []
        self.avg:  list = []
        self.clear()

    def add(self, v: float):
        self.data.append(float(v))
        self.avg.append(float(np.mean(self.data[-20:])))
        self._redraw()

    def clear(self):
        self.data.clear()
        self.avg.clear()
        self.delete('all')
        self.create_text(150, 25, text='Oczekiwanie na dane…',
                         fill=C['text3'], font=(FONT, 9))

    def _redraw(self):
        self.delete('all')
        w   = self.winfo_width()  or 300
        h   = self.winfo_height() or 100
        pad = 8
        pts = self.data[-200:]
        n   = len(pts)
        if n < 2:
            return
        iw, ih = w - 2 * pad, h - 2 * pad - 14
        lo  = min(min(pts), 0)
        hi  = max(max(pts), 1)
        rng = hi - lo or 1

        for seria, kolor in ((pts, C['gline']), (self.avg[-200:], C['gavg'])):
            xy = [c for i, v in enumerate(seria)
                  for c in (pad + i / (n - 1) * iw, pad + (1 - (v - lo) / rng) * ih)]
            self.create_line(*xy, fill=kolor, width=1)

        self.create_text(pad, h - 4, text=f'Max {int(hi)}',
                         fill=C['text3'], font=(FONT, 7), anchor='w')
        self.create_text(w - pad, h - 4, text=f'n={len(self.data)}',
                         fill=C['text3'], font=(FONT, 7), anchor='e')


# ══════════════════════════════════════════════════════════════════════
# ModelList – lista plików .pth
# ══════════════════════════════════════════════════════════════════════

class ModelList(tk.Frame):
    """Przeglądarka zapisanych modeli z katalogu models/."""

    def __init__(self, parent, on_select=None, **kw):
        super().__init__(parent, bg=C['panel'], **kw)
        self.on_select = on_select

        hdr = tk.Frame(self, bg=C['panel'])
        hdr.pack(fill='x', padx=8, pady=(6, 2))
        tk.Label(hdr, text='Dostępne modele', bg=C['panel'], fg=C['text'],
                 font=(FONT, 10, 'bold')).pack(side='left')
        tk.Button(hdr, text='↺', command=self.reload, bg=C['btn'], fg=C['text2'],
                  font=(FONT, 9), relief='flat', padx=4,
                  cursor='hand2').pack(side='right')

        frame = tk.Frame(self, bg=C['panel'])
        frame.pack(fill='both', expand=True, padx=6, pady=(0, 6))
        sb = tk.Scrollbar(frame)
        sb.pack(side='right', fill='y')
        self.lb = tk.Listbox(frame, yscrollcommand=sb.set, height=6,
                             bg=C['panel2'], fg=C['text'],
                             selectbackground='#004b2a', selectforeground=C['accent'],
                             font=(FONT, 9), borderwidth=0, highlightthickness=0,
                             activestyle='none')
        self.lb.pack(fill='both', expand=True)
        sb.config(command=self.lb.yview)
        self.lb.bind('<<ListboxSelect>>', lambda _: self._wybrano())
        self.reload()

    def reload(self):
        """Wczytuje listę plików .pth, najnowsze na górze."""
        self.lb.delete(0, 'end')
        if os.path.exists(KATALOG_MODELI):
            modele = sorted(
                (f for f in os.listdir(KATALOG_MODELI) if f.endswith('.pth')),
                key=lambda f: os.path.getmtime(os.path.join(KATALOG_MODELI, f)),
                reverse=True)
            for m in modele:
                self.lb.insert('end', m)
        if self.lb.size() > 0:
            self.lb.selection_set(0)
            self._wybrano()

    def _wybrano(self):
        if self.selected() and self.on_select:
            self.on_select(self.selected())

    def selected(self):
        sel = self.lb.curselection()
        return self.lb.get(sel[0]) if sel else None


# ══════════════════════════════════════════════════════════════════════
# Panele zakładek
# ══════════════════════════════════════════════════════════════════════

OPISY_STATYSTYK = {
    'best':    'Najwyższy wynik w tym treningu – po pierwszej ukończonej grze i przy '
               'każdym nowym rekordzie model zapisuje się jako <przebieg>_best.pth.',
    'epsilon': 'Szansa na losowy ruch (eksploracja). Startuje od 1.0 i maleje – '
               'agent coraz bardziej ufa temu, czego się nauczył.',
    'loss':    'Błąd sieci: jak bardzo przewidywane wartości Q różnią się od '
               'docelowych. Powinien maleć i się stabilizować.',
}

# Wszystkie rozmiary siatki są parzyste – A* potrzebuje cyklu Hamiltona,
# a ten na kwadratowej siatce n×n istnieje tylko dla parzystego n.
GRID_OPTS = [6, 8, 10, 12, 16, 20]


class Panel(tk.Frame):
    """Wspólna część zakładek: statystyki, wykres, przyciski start/stop, status.

    Podklasa ustawia POLA (etykieta, klucz, kolor, wiersz, kolumna)
    i buduje własną konfigurację w _konfiguracja().
    """
    POLA: list = []
    FORMATY: dict = {}

    def __init__(self, parent, app):
        super().__init__(parent, bg=C['panel'])
        self.app = app
        self.sv: dict = {}
        self._konfiguracja()

    def _siatka(self, cfg, row, opis=''):
        self.siatka = Stepper(cfg, row, 'Siatka:', GRID_OPTS, 1, _siatka, opis,
                              przy_zmianie=self._siatka_zmieniona)

    def _siatka_zmieniona(self, n):
        self.app.podgląd_siatki(n)

    def _statystyki(self):
        sts = _ramka(self, 'Statystyki')
        for tekst, klucz, kolor, r, c in self.POLA:
            self.sv[klucz] = tk.StringVar(value='—')
            et = _etykieta(sts, tekst)
            et.grid(row=r, column=c, sticky='w', padx=(4, 2), pady=2)
            if klucz in OPISY_STATYSTYK:
                Podpowiedź(et, OPISY_STATYSTYK[klucz])
            tk.Label(sts, textvariable=self.sv[klucz], bg=C['panel'], fg=kolor,
                     font=(FONT, 11, 'bold')).grid(row=r, column=c + 1, sticky='w',
                                                     padx=(0, 14))
        self.graph = StatsGraph(self, height=100)
        self.graph.pack(fill='x', padx=10, pady=(2, 4))

    def _przyciski(self, wiersze, stop_tekst='■  ZATRZYMAJ', stop_opis=''):
        """wiersze: lista wierszy, każdy to lista (tekst, cmd, bg, bg_h, opis)."""
        bf = tk.Frame(self, bg=C['panel'])
        bf.pack(fill='x', padx=10, pady=(2, 6))
        self.btn_start = []
        for wiersz in wiersze:
            rząd = tk.Frame(bf, bg=C['panel'])
            rząd.pack(fill='x', pady=2)
            for i, (tekst, cmd, bg, bg_h, opis) in enumerate(wiersz):
                b = _przycisk(rząd, tekst, cmd, bg, bg_h)
                b.pack(side='left', fill='x', expand=True,
                       padx=0 if len(wiersz) == 1 else ((0, 2) if i == 0 else (2, 0)))
                if opis:
                    Podpowiedź(b, opis)
                self.btn_start.append(b)
        self.btn_stop = _przycisk(bf, stop_tekst, self.app.stop, C['stop'], C['stop_h'])
        self.btn_stop.pack(fill='x', pady=(6, 2))
        self.btn_stop.config(state='disabled')
        if stop_opis:
            Podpowiedź(self.btn_stop, stop_opis)
        self.lbl_status = _etykieta(bf, 'Gotowy')
        self.lbl_status.pack(anchor='w')

    def update_stats(self, d: dict):
        """Wywoływana wyłącznie z głównego wątku (z _poll)."""
        for k, v in d.items():
            if k in self.sv:
                self.sv[k].set(self.FORMATY.get(k, '{}').format(v))
        if 'score' in d:
            self.graph.add(d['score'])

    def set_active(self, active: bool):
        for b in self.btn_start:
            b.config(state='disabled' if active else 'normal')
        self.btn_stop.config(state='normal' if active else 'disabled')

    def set_status(self, text: str, color: str = C['text2']):
        self.lbl_status.config(text=text, fg=color)

    @property
    def grid_size(self) -> int:
        return self.siatka.wartość


class DQNPanel(Panel):
    """Zakładka DQN: konfiguracja, statystyki, wykres, przyciski."""

    POLA = [('Wynik:', 'score', C['accent'], 0, 0), ('Najlepszy:', 'best', C['accent3'], 0, 2),
            ('Epizod:', 'episode', C['text'], 1, 0), ('Epsilon:', 'epsilon', C['accent2'], 1, 2),
            ('Loss:', 'loss', C['text2'], 2, 0)]
    FORMATY = {'epsilon': '{:.4f}', 'loss': '{:.5f}'}
    DOMYŚLNA_NAZWA = 'snake_model'

    def _konfiguracja(self):
        cfg = _ramka(self, 'Konfiguracja')
        self.epizody = Stepper(cfg, 0, 'Epizody:',
                               [50, 100, 200, 500, 1000, 5000, 10000, 25000, 50000, 100000], 2,
                               opis='Ile gier łącznie rozegra agent podczas treningu.')
        self.równolegle = Stepper(cfg, 2, 'Gier równolegle:', [1, 2, 4, 8, 16, 32, 64, 128], 0,
                                  opis='Tylko trening w tle: tyle gier toczy się naraz, a decyzje '
                                       'dla wszystkich liczy jedno zapytanie do sieci. Potem agent '
                                       'uczy się na zebranych ruchach. Więcej gier = lepsze '
                                       'wykorzystanie karty graficznej.')
        self.opóźnienie = Stepper(cfg, 4, 'Opóźnienie podglądu:', [1, 10, 25, 50, 100, 200], 1, _ms,
                                  opis='Tylko trening z podglądem: pauza między ruchami, żeby '
                                       'dało się oglądać grę. 1 ms = najszybciej.')
        self._siatka(cfg, 6, opis='Rozmiar planszy w kratkach. Większa plansza = '
                                  'trudniejsza gra i dłuższy trening.')
        # Urządzenie dla sieci: GPU tylko jeśli PyTorch widzi kartę z CUDA
        opcje = ['cuda', 'cpu'] if torch.cuda.is_available() else ['cpu']
        self.urządzenie_st = Stepper(
            cfg, 8, 'Sieć liczona na:', opcje, 0 if config.UŻYJ_GPU else len(opcje) - 1,
            lambda d: 'GPU' if d == 'cuda' else 'CPU', cyklicznie=True,
            opis='GPU = karta graficzna, CPU = procesor. Dotyczy uczenia i decyzji sieci; '
                 'sama gra zawsze działa na procesorze.' if len(opcje) > 1 else
                 'Brak karty z obsługą CUDA – dostępny tylko procesor.')

        # Nazwa zapisywanych modeli (puste pole = nazwa domyślna)
        _etykieta(cfg, 'Nazwa modelu:').grid(row=10, column=0, sticky='w',
                                             padx=(4, 8), pady=(3, 0))
        self._nazwa_var = tk.StringVar()
        tk.Entry(cfg, textvariable=self._nazwa_var, width=16, bg=C['panel2'],
                 fg=C['accent'], insertbackground=C['text'], relief='flat',
                 font=(FONT, 10, 'bold')).grid(row=10, column=1, columnspan=3,
                                               sticky='we', pady=(3, 0))
        self._pliki = _opis(cfg, '')
        self._pliki.grid(row=11, column=0, columnspan=4, sticky='w', padx=4, pady=(0, 4))
        self._nazwa_var.trace_add('write', lambda *_: self._odśwież_pliki())
        self._odśwież_pliki()

        self._statystyki()
        szary = (C['btn'], C['btn_h'])
        self._przyciski([
            [('▶  Trening w tle', lambda: self.app.go_train('hybrid'), C['grn'], C['grn_h'],
              'Agent rozgrywa naraz tyle gier, ile ustawiono w „Gier równolegle” (bez '
              'podglądu), potem uczy się na zebranych ruchach. Najszybszy tryb.')],
            [('▶  Trening z podglądem', lambda: self.app.go_train('cpu'), *szary,
              'Agent uczy się po każdym ruchu, a gra jest widoczna na planszy. Wolniej, '
              'ale widać postępy. Urządzenie wybierasz w „Sieć liczona na”.')],
            [('▶  Testuj', self.app.go_test, C['blue'], C['blue_h'],
              'Gra modelem zaznaczonym na liście – bez uczenia i bez losowych ruchów.')],
            [('↺  Kontynuuj w tle', lambda: self.app.go_continue('hybrid'), *szary,
              'Wczytuje zaznaczony model i trenuje go dalej w tle.'),
             ('↺  Kontynuuj z podgl.', lambda: self.app.go_continue('cpu'), *szary,
              'Wczytuje zaznaczony model i trenuje go dalej z podglądem.')],
        ], stop_opis='Przerywa trening lub test. Przerwany trening też zapisuje '
                     'model finalny (<przebieg>_final.pth).')

    def _siatka_zmieniona(self, n):
        self._odśwież_pliki()
        super()._siatka_zmieniona(n)

    # ── Nazwy zapisywanych modeli ────────────────────────────────────

    def _nazwa_bazowa(self) -> str:
        """Nazwa z pola bez znaków zakazanych w nazwach plików Windows."""
        nazwa = self._nazwa_var.get().strip()
        if nazwa.lower().endswith('.pth'):
            nazwa = nazwa[:-4]
        nazwa = ''.join('_' if z in '<>:"/\\|?*' else z for z in nazwa).strip(' .')
        return nazwa or self.DOMYŚLNA_NAZWA

    def wzorzec_przebiegu(self) -> str:
        """Podgląd nazwy przed startem, np. 'snake_model_dqn_8x8_<data>'.
        Dokładną nazwę (z datą, godziną i losową końcówką) nadaje go_train."""
        n = self.grid_size
        return f'{self._nazwa_bazowa()}_dqn_{n}x{n}_<data>'

    def _odśwież_pliki(self):
        wzór = self.wzorzec_przebiegu()
        puste = '' if self._nazwa_var.get().strip() else 'Puste pole = nazwa domyślna. '
        self._pliki.config(text=f'{puste}Zapisze: {wzór}_best.pth i _final.pth')


class AStarPanel(Panel):
    POLA = [('Wynik:', 'score', C['accent'], 0, 0), ('Najlepszy:', 'best', C['accent3'], 0, 2),
            ('Gra:', 'game', C['text'], 1, 0), ('Wygrane:', 'wins', C['accent2'], 1, 2)]

    def _konfiguracja(self):
        cfg = _ramka(self, 'Konfiguracja')
        self.opóźnienie = Stepper(cfg, 0, 'Szybkość:', [0, 10, 25, 50, 100, 200, 500], 3, _ms)
        self._siatka(cfg, 1)
        self._statystyki()
        self._przyciski([[('▶  Uruchom A*', self.app.go_astar, C['blue'], C['blue_h'], '')]])


class PlayerPanel(Panel):
    """Zakładka Gracz: szybkość, sterowanie, statystyki, przyciski."""

    POLA = [('Wynik:', 'score', C['accent'], 0, 0), ('Najlepszy:', 'best', C['accent3'], 0, 2),
            ('Gra:', 'game', C['text'], 1, 0)]

    def _konfiguracja(self):
        cfg = _ramka(self, 'Konfiguracja')
        self.szybkość = Stepper(cfg, 0, 'Krok co:', [200, 150, 120, 100, 80, 60], 2, _ms)
        self._siatka(cfg, 1)
        ctl = _ramka(self, 'Sterowanie')
        for txt in ('← ↑ ↓ →  lub  W A S D  –  kierunek',
                    'Spacja  –  start / pauza / nowa gra'):
            _etykieta(ctl, txt, C['text']).pack(anchor='w', padx=6, pady=1)
        self._statystyki()
        self._przyciski([[('▶  Zagraj', self.app.go_player, C['grn'], C['grn_h'], '')]],
                        stop_tekst='■  ZAKOŃCZ')


# ══════════════════════════════════════════════════════════════════════
# App – główne okno
# ══════════════════════════════════════════════════════════════════════

class App(tk.Tk):
    """Główna aplikacja – zarządza wątkami i spina komponenty."""

    def __init__(self):
        super().__init__()
        self.title('Snake AI  ·  Modular GUI')
        self.configure(bg=C['bg'])
        self.minsize(900, 620)

        # Stan współdzielony z wątkami
        self.agent = None
        self.worker: threading.Thread = None
        self.stop_ev = threading.Event()   # GUI → wątek: „zatrzymaj się”
        self.sq = queue.Queue()            # wątek → GUI: statystyki i sygnał końca
        self.game_state: dict = None       # wątek → GUI: co narysować (pod blokadą)
        self.glock = threading.Lock()
        self._tick = 0
        self._active = False
        self._sel_model = None
        self._active_mode = 'dqn'
        self._pl_sesja = 0                 # chroni przed podwójną pętlą gracza

        self._build_ui()
        self._dopasuj_do_ekranu()
        self._poll()

    # ── Layout ───────────────────────────────────────────────────────

    def _build_ui(self):
        # nagłówek
        hdr = tk.Frame(self, bg='#0e0e1a', height=44)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)
        tk.Label(hdr, text='Snake AI  ·  Deep Q-Network', bg='#0e0e1a', fg=C['accent'],
                 font=(FONT, 13, 'bold')).pack(side='left', padx=14)
        # sprzęt (prawa strona nagłówka): procesor i karta graficzna w dwóch wierszach
        sprzęt = wykryj_sprzęt()
        hw = tk.Frame(hdr, bg='#0e0e1a')
        hw.pack(side='right', padx=14)
        for tekst, wartość, kolor in (
                ('CPU:', sprzęt['cpu'], C['text2']),
                ('GPU:', sprzęt['gpu'] or 'brak obsługi CUDA',
                 C['text2'] if sprzęt['gpu'] else C['text3'])):
            wiersz = tk.Frame(hw, bg='#0e0e1a')
            wiersz.pack(anchor='e')
            tk.Label(wiersz, text=tekst, bg='#0e0e1a', fg=C['text3'],
                     font=(FONT, 8)).pack(side='left')
            tk.Label(wiersz, text=wartość, bg='#0e0e1a', fg=kolor,
                     font=(FONT, 8, 'bold')).pack(side='left', padx=(4, 0))
        Podpowiedź(hw, 'Logika gry zawsze działa na procesorze; karta graficzna '
                       'przyspiesza tylko obliczenia sieci.')
        tk.Frame(self, bg=C['border'], height=1).pack(fill='x', side='top')

        # stopka z ostatnim komunikatem
        tk.Frame(self, bg=C['border'], height=1).pack(fill='x', side='bottom')
        ftr = tk.Frame(self, bg='#0c0c16', height=26)
        ftr.pack(fill='x', side='bottom')
        ftr.pack_propagate(False)
        self.lbl_log = tk.Label(ftr, text='', bg='#0c0c16', fg=C['text3'], font=(FONT, 8))
        self.lbl_log.pack(side='left', padx=10, pady=4)

        main = tk.Frame(self, bg=C['bg'])
        main.pack(fill='both', expand=True, side='top')

        # prawy panel: zakładki algorytmów (stała szerokość) + pionowy separator
        right = tk.Frame(main, bg=C['panel'], width=420)
        right.pack(side='right', fill='y')
        right.pack_propagate(False)
        tk.Frame(main, bg=C['border'], width=1).pack(side='right', fill='y')

        # lewy panel: plansza (rośnie z oknem) + lista modeli na dole
        left = tk.Frame(main, bg=C['panel'])
        left.pack(side='left', fill='both', expand=True)
        self.model_list = ModelList(left, on_select=self._on_model_sel)
        self.model_list.pack(side='bottom', fill='x')
        self._model_sep = tk.Frame(left, bg=C['border'], height=1)
        self._model_sep.pack(side='bottom', fill='x')
        self._lista_widoczna = True
        self.game_canvas = GameCanvas(left)
        self.game_canvas.pack(fill='both', expand=True)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=C['panel'], borderwidth=0)
        style.configure('TNotebook.Tab', background=C['panel2'], foreground=C['text2'],
                        font=(FONT, 10), padding=[14, 6])
        style.map('TNotebook.Tab', background=[('selected', C['panel'])],
                  foreground=[('selected', C['text'])])

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill='both', expand=True)
        self._panele, self._zakładki = {}, {}
        for klucz, tytuł, Klasa in (('dqn', 'DQN', DQNPanel), ('astar', 'A*', AStarPanel),
                                    ('player', 'Gracz', PlayerPanel)):
            ramka = tk.Frame(self.nb, bg=C['panel'])
            self.nb.add(ramka, text=f'  {tytuł}  ')
            panel = Klasa(ramka, app=self)
            panel.pack(fill='both', expand=True)
            self._panele[klucz] = panel
            self._zakładki[str(ramka)] = klucz
        self.dqn = self._panele['dqn']
        self.nb.bind('<<NotebookTabChanged>>', self._on_tab_changed)

    # ── Pętla odświeżania (główny wątek, ~30 razy na sekundę) ────────

    def _poll(self):
        self._tick += 1
        panel = self._panele[self._active_mode]

        # Wiadomości od wątku roboczego
        while not self.sq.empty():
            d = self.sq.get_nowait()
            if d.get('done'):
                self._zakończ(d.get('zapisane'))
            elif 'benchmark' in d:
                self._log(d['benchmark'])
            else:
                panel.update_stats(d)

        # Odświeżenie planszy
        if self._active:
            with self.glock:
                gs = self.game_state
            if gs:
                self.game_canvas.update_state(gs, self._tick)
                panel.sv['score'].set(str(gs['score']))
            else:
                self.game_canvas.show_message(
                    ['Trening hybrydowy', 'działa w tle…', '',
                     f"Epizod: {self.dqn.sv['episode'].get()}"], color=C['accent'])

        # Wątek skończył się bez sygnału 'done' (np. przerwany test)
        if self._active and self.worker and not self.worker.is_alive():
            self._zakończ()

        self.after(33, self._poll)

    def _zakończ(self, zapisane=None):
        """Sprząta po zakończonym trybie i odblokowuje przyciski."""
        self._set_active(False)
        for p in self._panele.values():
            p.set_status('Gotowy')
        if self._active_mode == 'dqn':
            self.model_list.reload()
            self._log(f'Zakończono. Zapisano: {zapisane}' if zapisane else 'Zakończono.')
        else:
            self._log('Gra zakończona.' if self._active_mode == 'player' else 'A* zatrzymany.')
        with self.glock:
            self.game_state = None

    # ── Pomoce ──────────────────────────────────────────────────────

    def _log(self, msg: str):
        self.lbl_log.config(text=msg)

    def _on_model_sel(self, name: str):
        self._sel_model = name

    def _set_active(self, v: bool):
        self._active = v
        for p in self._panele.values():
            p.set_active(v)
        if not v:
            self.game_canvas.update_state(None)

    def _dopasuj_do_ekranu(self):
        """Otwiera okno zmaksymalizowane (z paskiem zadań, nie pełny ekran)."""
        try:
            self.state('zoomed')                     # Windows / macOS
        except tk.TclError:
            try:
                self.attributes('-zoomed', True)     # Linux
            except tk.TclError:
                self.geometry(f'{self.winfo_screenwidth()}x'
                              f'{self.winfo_screenheight()}+0+0')

    def _on_tab_changed(self, _event=None):
        zakładka = self._zakładki.get(self.nb.select(), 'dqn')

        # Wyjście z zakładki Gracz kończy grę – inaczej przyciski DQN/A*
        # zostają wyszarzone, bo tryb gracza wciąż jest aktywny.
        if self._active and self._active_mode == 'player' and zakładka != 'player':
            self.stop()

        # Lista modeli ma sens tylko w DQN – gdzie indziej plansza dostaje miejsce
        if (zakładka == 'dqn') != self._lista_widoczna:
            self._lista_widoczna = zakładka == 'dqn'
            if self._lista_widoczna:
                # 'before' przywraca pierwotną kolejność: lista na dole, nad nią kreska
                self.model_list.pack(side='bottom', fill='x', before=self.game_canvas)
                self._model_sep.pack(side='bottom', fill='x', before=self.game_canvas)
            else:
                self.model_list.pack_forget()
                self._model_sep.pack_forget()

        self.podgląd_siatki(self._panele[zakładka].grid_size)

    def podgląd_siatki(self, n: int):
        """Pokazuje pustą siatkę n×n – tylko gdy nic nie działa."""
        if not self._active:
            self.game_canvas.set_grid(n)

    def _selected(self):
        return self._sel_model or self.model_list.selected()

    def _przygotuj(self, tryb: str, status: str, kolor: str) -> int:
        """Wspólny początek każdego trybu. Zwraca rozmiar siatki."""
        panel = self._panele[tryb]
        self._active_mode = tryb
        self.stop_ev.clear()
        while not self.sq.empty():          # wyrzuć resztki po poprzednim trybie
            self.sq.get_nowait()
        panel.graph.clear()
        with self.glock:
            self.game_state = None
        self._set_active(True)
        panel.set_status(status, kolor)
        n = panel.grid_size
        self.game_canvas.set_grid(n)
        self._game_params = dict(szerokość=n * ROZMIAR_BLOKU, wysokość=n * ROZMIAR_BLOKU,
                                 rozmiar_bloku=ROZMIAR_BLOKU)
        return n

    def _uruchom(self, cel, *args):
        self.worker = threading.Thread(target=cel, args=args, daemon=True)
        self.worker.start()

    def _wczytaj_zaznaczony(self):
        """Agent z modelem zaznaczonym na liście albo None."""
        sel = self._selected()
        if not sel or self._active:
            return None
        agent = DQNAgent(11, 3, ROZMIAR_UKRYTY, urządzenie=self.dqn.urządzenie_st.wartość)
        if agent.wczytaj(os.path.join(KATALOG_MODELI, sel)):
            return agent
        self._log(f'Błąd wczytywania: {sel}')
        return None

    def _publikuj(self, game, **extra):
        """Wątek → GUI: aktualny stan planszy do narysowania."""
        with self.glock:
            self.game_state = dict(snake=[list(s) for s in game.snake],
                                   food=list(game.jedzenie), score=game.wynik,
                                   won=game.wygrana, **extra)

    # ── Akcje wywoływane z UI ────────────────────────────────────────

    def go_train(self, mode: str, agent=None):
        if self._active:
            return
        self.agent = agent or DQNAgent(11, 3, ROZMIAR_UKRYTY,
                                       urządzenie=self.dqn.urządzenie_st.wartość)
        n = self._przygotuj('dqn', 'Trening…', C['accent3'])
        # Jeden identyfikator przebiegu dla CSV, JSON i obu plików modelu –
        # kolejny trening o tej samej nazwie nie nadpisze wcześniejszych wag.
        przebieg = nazwa_przebiegu(self.dqn._nazwa_bazowa(), 'dqn', n)
        best_f, final_f = f'{przebieg}_best.pth', f'{przebieg}_final.pth'
        self._plik_best = os.path.join(KATALOG_MODELI, best_f)
        self._plik_final = os.path.join(KATALOG_MODELI, final_f)
        self._best_zapisany = False
        epizody = self.dqn.epizody.wartość
        tryb = 'w tle' if mode == 'hybrid' else 'z podglądem'
        urz = 'GPU' if self.agent.device.type == 'cuda' else 'CPU'
        # Przebieg treningu trafia do wyniki/*.csv (wykresy: wykresy.py)
        self._liczba_pól = n * n
        self._dziennik = Dziennik(
            przebieg,
            {'tryb': f'trening {tryb}', 'siatka': n, 'epizody': epizody,
             'plik_best': best_f, 'plik_final': final_f,
             'gier_rownolegle': self.dqn.równolegle.wartość if mode == 'hybrid' else 1,
             'urzadzenie': self.agent.device.type, **ustawienia_z_config()})
        self._log(f'Trening {tryb} | sieć na {urz} | {epizody} ep | '
                  f'siatka {n}×{n} | zapis: {best_f}, {final_f}')
        if mode == 'hybrid':
            self._uruchom(self._th_hybrid, epizody, self.dqn.równolegle.wartość)
        else:
            self._uruchom(self._th_cpu, epizody)

    def go_test(self):
        agent = self._wczytaj_zaznaczony()
        if agent is None:
            return
        self.agent = agent
        n = self._przygotuj('dqn', 'Testowanie', C['accent'])
        self._log(f'Testowanie: {self._selected()} | siatka {n}×{n}')
        self._uruchom(self._th_test)

    def go_continue(self, mode: str):
        agent = self._wczytaj_zaznaczony()
        if agent is not None:
            self.go_train(mode, agent)

    def go_astar(self):
        if self._active:
            return
        n = self._przygotuj('astar', 'A* działa…', C['accent'])
        self._log(f'A* | siatka {n}×{n}')
        self._uruchom(self._th_astar)

    def stop(self):
        self.stop_ev.set()
        for p in self._panele.values():
            p.set_status('Zatrzymywanie…', C['danger'])

    # ── Wątki robocze ────────────────────────────────────────────────

    def _push(self, score, best, ep, total, loss):
        """Wątek → kolejka → główny wątek."""
        self.sq.put(dict(score=score, best=best, episode=f'{ep} / {total}',
                         epsilon=self.agent.epsilon, loss=loss))

    def _zapisz_final(self):
        self._dziennik.zamknij('przerwany przyciskiem Stop' if self.stop_ev.is_set()
                               else 'zakończony')
        self.agent.save(self._plik_final)
        # Plik best zgłaszamy tylko, jeśli zapisał go TEN trening
        pliki = ([self._plik_best] if self._best_zapisany else []) + [self._plik_final]
        self.sq.put({'done': True, 'zapisane': ', '.join(os.path.basename(f) for f in pliki)})

    def _th_hybrid(self, total, parallel):
        """Porcja gier naraz (jedno zapytanie do sieci na ruch), potem uczenie."""
        best, ep = 0, 0
        t_zbieranie = t_trening = 0.0

        for ch in range((total + parallel - 1) // parallel):
            if self.stop_ev.is_set():
                break
            t0 = time.perf_counter()
            exps, gry = uruchom_epizody(self.agent, self._game_params,
                                        min(parallel, total - ch * parallel),
                                        stop_ev=self.stop_ev)
            t_zbieranie += time.perf_counter() - t0

            # Gry przerwane przyciskiem Stop nie są liczone jako epizody
            gry = ukończone(gry)
            scores = [g['wynik'] for g in gry]
            ep += len(gry)
            for e in exps:
                self.agent.zapamiętaj(*e)
            ostatni = scores[-1] if scores else 0
            epsilon_gry = self.agent.epsilon   # ε, z którym rozegrano tę porcję

            # Rekord zapisujemy PRZED uczeniem – plik zawiera dokładnie te wagi,
            # którymi rozegrano grę z rekordem (uczenie poniżej je zmienia).
            najl = best   # najlepszy wynik sprzed tej porcji (do CSV)
            # Zapis po pierwszej ukończonej porcji (także gdy wszystkie gry dały 0)
            # i przy każdym nowym rekordzie
            if scores and (not self._best_zapisany or max(scores) > best):
                best = max(scores)
                self.agent.save(self._plik_best)
                self._best_zapisany = True

            tl, nl = 0.0, 0
            t1 = time.perf_counter()
            for i in range(min(len(exps), ITERACJE_UCZENIA)):
                if self.stop_ev.is_set():
                    break
                l = self.agent.ucz_się()
                if l is not None:
                    tl += l
                    nl += 1
                if nl > 0 and i % 200 == 199:
                    self._push(ostatni, best, ep, total, tl / nl)
            t_trening += time.perf_counter() - t1

            self._push(ostatni, best, ep, total, tl / nl if nl else 0.0)

            # Zapis do CSV: jeden wiersz na ukończoną grę z tej porcji
            for i, g in enumerate(gry):
                najl = max(najl, g['wynik'])
                self._dziennik.zapisz(ep - len(gry) + i + 1, g['wynik'], najl, self._liczba_pól,
                                      kroki=g['kroki'], wygrana=g['wygrana'],
                                      epsilon=epsilon_gry,
                                      strata=tl / nl if nl else None,
                                      powód=g['powód'])

            # Co 10 porcji: ile czasu zajęło granie, a ile uczenie
            if (ch + 1) % 10 == 0:
                razem = t_zbieranie + t_trening
                if razem > 0:
                    self.sq.put({'benchmark':
                        f'Ep {ep}: zbieranie {t_zbieranie / razem:.0%}  '
                        f'trening {t_trening / razem:.0%}  '
                        f'({t_zbieranie:.1f}s / {t_trening:.1f}s)'})
                t_zbieranie = t_trening = 0.0

        self._zapisz_final()

    def _th_cpu(self, total):
        """Jeden ruch → zapis do pamięci → jeden krok uczenia; gra widoczna na planszy."""
        game = UproszczonySnake(**self._game_params)
        best = 0

        for ep_i in range(total):
            if self.stop_ev.is_set():
                break
            stan = game.reset()
            done, score, straty = False, 0, []
            epsilon_gry = self.agent.epsilon   # ε na początku tej gry
            while not done and not self.stop_ev.is_set():
                akcja = self.agent.pobierz_akcję(stan)
                nst, nagroda, done, score = game.krok(akcja)
                self.agent.zapamiętaj(stan, akcja, nagroda, nst, done)
                stan = nst
                l = self.agent.ucz_się()
                if l is not None:
                    straty.append(l)
                self._publikuj(game)
                time.sleep(self.dqn.opóźnienie.wartość / 1000)

            if not done:
                break   # gra przerwana przyciskiem Stop – nie liczymy jej

            # W tym trybie wagi zmieniają się po każdym ruchu, więc plik „best”
            # to stan sieci tuż po grze z rekordem, a nie jedna stała strategia.
            if not self._best_zapisany or score > best:
                best = score
                self.agent.save(self._plik_best)
                self._best_zapisany = True
            self._push(score, best, ep_i + 1, total, float(np.mean(straty)) if straty else 0.0)
            self._dziennik.zapisz(ep_i + 1, score, best, self._liczba_pól,
                                  kroki=game.iteracja_klatki, wygrana=game.wygrana,
                                  epsilon=epsilon_gry,
                                  strata=float(np.mean(straty)) if straty else None,
                                  powód=game.powód_końca)

        self._zapisz_final()

    def _th_test(self):
        """Gra wczytanym modelem bez uczenia i bez losowych ruchów."""
        game = UproszczonySnake(**self._game_params)
        agent = self.agent
        agent.model.eval()   # wyłącza dropout – deterministyczne decyzje
        agent.epsilon = 0.0  # bez losowych ruchów
        best, ep = 0, 0

        while not self.stop_ev.is_set():
            stan = game.reset()
            done, score = False, 0
            while not done and not self.stop_ev.is_set():
                stan, _, done, score = game.krok(agent.pobierz_akcję(stan))
                self._publikuj(game)
                time.sleep(0.05)   # ~20 fps w trybie testowania
            best, ep = max(best, score), ep + 1
            self.sq.put(dict(score=score, best=best, episode=str(ep), epsilon=0.0, loss=0.0))

    def _th_astar(self):
        game = UproszczonySnake(**self._game_params)
        best, game_n, wins = 0, 0, 0

        while not self.stop_ev.is_set():
            game.reset()
            done, score = False, 0
            while not done and not self.stop_ev.is_set():
                akcja, ścieżka = astar_akcja(game)
                _, _, done, score = game.krok(akcja)
                self._publikuj(game, path=ścieżka)
                time.sleep(self._panele['astar'].opóźnienie.wartość / 1000)

            best, game_n = max(best, score), game_n + 1
            if game.wygrana:
                wins += 1
                self.stop_ev.wait(2.0)   # chwila na obejrzenie pełnej planszy
            self.sq.put({'score': score, 'best': best, 'game': game_n,
                         'wins': f'{wins}/{game_n}'})

        self.sq.put({'done': True})

    # ── Gracz (sterowanie z klawiatury, w głównym wątku przez after) ──

    _KLAWISZE = {'up': Kierunek.GÓRA, 'w': Kierunek.GÓRA,
                 'down': Kierunek.DÓŁ, 's': Kierunek.DÓŁ,
                 'left': Kierunek.LEWO, 'a': Kierunek.LEWO,
                 'right': Kierunek.PRAWO, 'd': Kierunek.PRAWO}

    def go_player(self):
        if self._active:
            return
        n = self._przygotuj('player', 'Gra trwa', C['accent'])
        self.worker = None                # gra działa w głównym wątku (after)
        self._log(f'Gracz | siatka {n}×{n}')
        self._pl_game = UproszczonySnake(**self._game_params)
        self._pl_best, self._pl_n = 0, 0
        self._pl_nowa_gra()

        # Klawisze łapiemy globalnie; fokus na canvas, żeby strzałki nie
        # przełączały zakładek notebooka.
        self.bind_all('<KeyPress>', self._pl_klawisz)
        self.game_canvas.canvas.focus_set()

        self._pl_sesja += 1
        self._pl_tick(self._pl_sesja)

    def _pl_nowa_gra(self):
        self._pl_game.reset()
        self._pl_skręty = []              # bufor wciśniętych kierunków
        self._pl_stan = 'gotowy'          # gotowy → gra → pauza / koniec
        self._publikuj(self._pl_game, overlay=['GOTOWY?', 'Strzałka lub Spacja – start'])

    def _pl_klawisz(self, e):
        if not self._active or self._active_mode != 'player':
            return

        if e.keysym == 'space':
            if self._pl_stan == 'gra':
                self._pl_stan = 'pauza'
                self._publikuj(self._pl_game, overlay=['PAUZA', 'Spacja – wznów'])
            elif self._pl_stan in ('gotowy', 'pauza'):
                self._pl_stan = 'gra'
            elif self._pl_stan == 'koniec':
                self._pl_nowa_gra()
            return 'break'

        kier = self._KLAWISZE.get(e.keysym.lower())
        if kier is None or self._pl_stan == 'koniec':
            return

        # Porównujemy z ostatnim zakolejkowanym kierunkiem, nie z obecnym –
        # dzięki temu szybkie "góra, lewo" w jednej klatce działa poprawnie,
        # a zawrócenie o 180° jest ignorowane.
        ostatni = self._pl_skręty[-1] if self._pl_skręty else self._pl_game.Kierunek
        zawrót = (kier.value - ostatni.value) % 4 == 2
        if kier != ostatni and not zawrót and len(self._pl_skręty) < 3:
            self._pl_skręty.append(kier)

        if self._pl_stan in ('gotowy', 'pauza'):
            self._pl_stan = 'gra'
        return 'break'

    def _pl_tick(self, sesja):
        if sesja != self._pl_sesja:
            return                         # stara pętla po restarcie – wygaś
        if self.stop_ev.is_set():
            self.unbind_all('<KeyPress>')
            self.sq.put({'done': True})
            return

        if self._pl_stan == 'gra':
            g = self._pl_game
            akcja = g.akcja_do(self._pl_skręty.pop(0)) if self._pl_skręty else 0
            _, _, done, score = g.krok(akcja)
            if done:
                self._pl_n += 1
                self._pl_best = max(self._pl_best, score)
                self._pl_stan = 'koniec'
                self.sq.put({'score': score, 'best': self._pl_best, 'game': self._pl_n})
                tytuł = 'WYGRANA!' if g.wygrana else 'KONIEC GRY'
                self._publikuj(g, overlay=[tytuł, f'Wynik: {score}', 'Spacja – nowa gra'])
            else:
                self._publikuj(g)

        self.after(self._panele['player'].szybkość.wartość, lambda: self._pl_tick(sesja))


if __name__ == '__main__':
    App().mainloop()
