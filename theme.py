import tkinter as tk

BG = "#000000"
FG = "#33ff33"
DIM = "#0a7a0a"
SCAN = "#031a03"
FONT = "Consolas"


def shade(v):
    """Intensity 0..1 -> phosphor green."""
    g = int(v * 255)
    return f"#{int(g * 0.1):02x}{g:02x}{int(g * 0.2):02x}"


def shade_neg(v):
    g = int(v * 255)
    return f"#{g:02x}{int(g * 0.15):02x}{int(g * 0.15):02x}"


def make_button(parent, text, cmd):
    b = tk.Button(parent, text=text, command=cmd, bg=BG, fg=FG,
                  activebackground=FG, activeforeground=BG, relief="flat", bd=0,
                  highlightthickness=1, highlightbackground=FG, highlightcolor=FG,
                  font=(FONT, 11, "bold"), padx=12, pady=4, cursor="hand2")
    b.bind("<Enter>", lambda e: b.config(bg=FG, fg=BG))
    b.bind("<Leave>", lambda e: b.config(bg=BG, fg=FG))
    return b