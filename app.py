import os
import time
import tkinter as tk

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageTk

from attack import fgsm
from model import Net
from preprocess import preprocess
from theme import BG, DIM, FG, FONT, SCAN, make_button, shade, shade_neg
from viz import mosaic, to_green

HERE = os.path.dirname(os.path.abspath(__file__))

CANVAS = 280 # drawing area in pixels
R = 10 # brush radius
CELL = 6 # screen pixels per MNIST pixel in the preview
SAVE_DIR = os.path.join(HERE, "corrections")
GW, GH = 1120, 700 # network graph canvas size (GW is the maximum, it shrinks on small screens)
TL_SHOW, TL_W, TL_H = 4, 71, 100 # stroke timeline: cards shown, card width, card height

# name, shape label, nodes drawn, real size
LAYERS = [
    ("INPUT", "1 x 28 x 28", 1, 1),
    ("CONV1", "32 @ 28x28", 8, 32),
    ("CONV2", "64 @ 14x14", 8, 64),
    ("FC1", "128", 16, 128),
    ("OUTPUT", "10", 10, 10),
]


class App:
    def __init__(self, root):
        self.root = root
        root.tk.call("tk", "scaling", 96 / 72) # fonts sized as at 100% Windows scaling
        self.model = Net()
        self.model.load_state_dict(torch.load(os.path.join(HERE, "mnist_cnn.pt"), map_location="cpu"))
        self.model.eval()

        root.title("MNIST_RECOGNIZER")
        root.configure(bg=BG)
        root.state("zoomed") # maximized
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))

        # header
        tk.Label(root, text="> MNIST_RECOGNIZER.EXE", font=(FONT, 16, "bold"),
                 fg=FG, bg=BG).grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 0))
        tk.Label(root, text="  cnn // pytorch // mnist", font=(FONT, 10),
                 fg=DIM, bg=BG).grid(row=1, column=0, columnspan=2, sticky="w", padx=16)

        # left: input
        left = tk.Frame(root, bg=BG)
        left.grid(row=2, column=0, padx=16, pady=12, sticky="nw")
        tk.Label(left, text="[ INPUT ]", font=(FONT, 11, "bold"), fg=FG, bg=BG).pack(anchor="w")

        border = tk.Frame(left, bg=FG, padx=2, pady=2)
        border.pack(pady=(4, 0), anchor="w")
        self.canvas = tk.Canvas(border, width=CANVAS, height=CANVAS, bg=BG,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        for y in range(0, CANVAS, 4): # CRT scanlines, drawn above the strokes
            self.canvas.create_line(0, y, CANVAS, y, fill=SCAN, tags="scan")

        tk.Label(left, text="draw | right-click or [C] = clear | [0-9] = save drawing as that digit",
                 font=(FONT, 9), fg=DIM, bg=BG, wraplength=CANVAS,
                 justify="left").pack(anchor="w", pady=(4, 0))

        # stroke timeline: one card per finished stroke
        tk.Label(left, text="[ STROKE TIMELINE ]", font=(FONT, 10, "bold"),
                 fg=FG, bg=BG).pack(anchor="w", pady=(14, 2))
        self.tl = tk.Canvas(left, width=TL_SHOW * TL_W, height=TL_H, bg=BG,
                            highlightthickness=0)
        self.tl.pack(anchor="w")
        tk.Label(left, text="what the network saw after each stroke", font=(FONT, 9),
                 fg=DIM, bg=BG).pack(anchor="w")

        self.img = Image.new("L", (CANVAS, CANVAS), 0)
        self.draw = ImageDraw.Draw(self.img)
        self.last = None
        self.cur = None # last preprocessed 28x28 array, used when saving a sample
        self.cur_probs = None # probabilities for the current drawing
        self.strokes = [] # one (28x28 array, probabilities) per finished stroke
        self.tl_imgs = []

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Button-3>", lambda e: self.clear())
        root.bind("<c>", lambda e: self.clear())
        root.bind("<a>", lambda e: self.attack())
        for d in "0123456789":
            root.bind(d, lambda e, d=d: self.save_sample(int(d)))

        # right: output
        right = tk.Frame(root, bg=BG)
        right.grid(row=2, column=1, padx=(0, 16), pady=12, sticky="nw")
        tk.Label(right, text="[ OUTPUT ]", font=(FONT, 11, "bold"), fg=FG, bg=BG).pack(anchor="w")

        top = tk.Frame(right, bg=BG)
        top.pack(anchor="w", pady=(4, 0))

        pborder = tk.Frame(top, bg=FG, padx=2, pady=2)
        pborder.pack(side="left")
        self.preview = tk.Canvas(pborder, width=28 * CELL, height=28 * CELL, bg=BG,
                                 highlightthickness=0)
        self.preview.pack()
        self.cells = []
        for r in range(28):
            for c in range(28):
                self.cells.append(self.preview.create_rectangle(
                    c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL, fill=BG, outline=""))

        info = tk.Frame(top, bg=BG)
        info.pack(side="left", padx=16)
        self.digit = tk.Label(info, text="_", font=(FONT, 80, "bold"), fg=FG, bg=BG, width=2)
        self.digit.pack()
        self.conf = tk.Label(info, text="CONF --", font=(FONT, 11), fg=DIM, bg=BG)
        self.conf.pack()

        tk.Label(right, text="28x28 // what the network sees", font=(FONT, 9),
                 fg=DIM, bg=BG).pack(anchor="w", pady=(2, 8))

        self.out = tk.Text(right, width=34, height=10, bg=BG, fg=DIM, font=(FONT, 11),
                           bd=0, highlightthickness=0, state="disabled", cursor="arrow")
        self.out.tag_configure("best", foreground=FG, font=(FONT, 11, "bold"))
        self.out.pack(anchor="w")

        row = tk.Frame(right, bg=BG)
        row.pack(anchor="w", pady=(10, 0))
        make_button(row, "[ CLEAR ]", self.clear).pack(side="left")
        make_button(row, "[ ATTACK ]", self.attack).pack(side="left", padx=8)
        self.eps = tk.DoubleVar(value=0.15)
        tk.Scale(right, from_=0.0, to=0.4, resolution=0.01, orient="horizontal",
                 variable=self.eps, label="FGSM eps", length=260, bg=BG, fg=FG,
                 troughcolor=SCAN, highlightthickness=0, bd=0,
                 activebackground=FG, font=(FONT, 9)).pack(anchor="w", pady=(6, 0))

        # feature maps
        # blank placeholders have the final size, so the layout never changes while drawing
        self.blank1 = ImageTk.PhotoImage(Image.new("RGB", (466, 234), BG))
        self.blank2 = ImageTk.PhotoImage(Image.new("RGB", (242, 242), BG))
        fm = tk.Frame(root, bg=BG)
        fm.grid(row=3, column=0, columnspan=2, padx=16, pady=(0, 8), sticky="nw")
        tk.Label(fm, text="[ CONV1 : 32 FILTERS ]", font=(FONT, 10, "bold"),
                 fg=FG, bg=BG).grid(row=0, column=0, sticky="w")
        tk.Label(fm, text="[ CONV2 : 64 FILTERS ]", font=(FONT, 10, "bold"),
                 fg=FG, bg=BG).grid(row=0, column=1, sticky="w", padx=(16, 0))
        self.fm1 = tk.Label(fm, image=self.blank1, bg=BG, bd=0)
        self.fm1.grid(row=1, column=0, sticky="nw")
        self.fm2 = tk.Label(fm, image=self.blank2, bg=BG, bd=0)
        self.fm2.grid(row=1, column=1, sticky="nw", padx=(16, 0))

        # network graph (right side, rows 2-3)
        # width = what is left of the screen after the two left columns
        self.gw = max(560, min(GW, root.winfo_screenwidth() - 790))
        self.build_graph()

        # status line with blinking cursor
        self.msg = "> awaiting input"
        self.cursor_on = True
        self.status = tk.Label(root, text=self.msg, font=(FONT, 11), fg=FG, bg=BG, anchor="w")
        self.status.grid(row=4, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12))
        self.blink()

    # drawing
    def on_press(self, e):
        self.last = None
        self.paint(e)

    def paint(self, e):
        x, y = e.x, e.y
        x0, y0 = self.last if self.last else (x, y)
        self.canvas.create_line(x0, y0, x, y, width=2 * R, fill=FG,
                                capstyle=tk.ROUND, tags="stroke")
        self.canvas.tag_raise("scan")
        self.draw.line([x0, y0, x, y], fill=255, width=2 * R)
        self.draw.ellipse([x - R, y - R, x + R, y + R], fill=255)
        self.last = (x, y)
        self.predict()

    def on_release(self, _):
        self.last = None
        self.record_stroke()

    def clear(self):
        self.canvas.delete("stroke")
        self.draw.rectangle([0, 0, CANVAS, CANVAS], fill=0)
        for item in self.cells:
            self.preview.itemconfig(item, fill=BG)
        self.digit.config(text="_")
        self.conf.config(text="CONF --")
        self.out.config(state="normal")
        self.out.delete("1.0", "end")
        self.out.config(state="disabled")
        self.fm1.config(image=self.blank1)
        self.fm2.config(image=self.blank2)
        self.reset_graph()
        self.cur = None
        self.strokes = []
        self.cur_probs = None
        self.tl.delete("all")
        self.msg = "> buffer cleared"

    def save_sample(self, label):
        if self.cur is None:
            self.msg = "> nothing to save, draw a digit first"
            return
        folder = os.path.join(SAVE_DIR, str(label))
        os.makedirs(folder, exist_ok=True)
        name = f"{int(time.time() * 1000)}.png"
        Image.fromarray((self.cur * 255).astype(np.uint8)).save(os.path.join(folder, name))
        total = sum(len(files) for _, _, files in os.walk(SAVE_DIR))
        self.clear()
        self.msg = f"> saved as '{label}' :: {total} samples in corrections/"

    # stroke timeline
    def record_stroke(self):
        if self.cur is None or self.cur_probs is None:
            return
        self.strokes.append((self.cur.copy(), self.cur_probs.copy()))
        self.draw_timeline()

    def draw_timeline(self):
        self.tl.delete("all")
        self.tl_imgs = [] # keep references, or Tk drops the images
        shown = self.strokes[-TL_SHOW:]
        first = len(self.strokes) - len(shown)
        for k, (arr, probs) in enumerate(shown):
            idx = first + k
            best = int(probs.argmax())
            conf = float(probs[best])
            changed = idx > 0 and int(self.strokes[idx - 1][1].argmax()) != best

            x0 = k * TL_W
            mid = x0 + (TL_W - 2) // 2
            self.tl.create_rectangle(x0, 0, x0 + TL_W - 2, TL_H - 1,
                                     outline=FG if changed else DIM,
                                     width=2 if changed else 1)
            img = ImageTk.PhotoImage(to_green(arr, 2))
            self.tl_imgs.append(img)
            self.tl.create_image(mid, 4, image=img, anchor="n")
            self.tl.create_text(mid, 68, text=f"S{idx + 1}", fill=DIM, font=(FONT, 8))
            self.tl.create_text(mid, 82, text=f"{best} {conf * 100:.0f}%", fill=FG,
                                font=(FONT, 11, "bold"))
            self.tl.create_rectangle(x0 + 6, TL_H - 9, x0 + 6 + (TL_W - 14) * conf, TL_H - 5,
                                     fill=FG, outline="")

    # inference
    def predict(self):
        arr = preprocess(self.img)
        if arr is None:
            return
        self.cur = arr
        self.cur_probs = self.infer(arr)

    def infer(self, arr):
        x = torch.from_numpy((arr - 0.1307) / 0.3081).float()[None, None]
        with torch.no_grad():
            out, a1, a2 = self.model(x, return_maps=True)
            probs = F.softmax(out, dim=1)[0].numpy()
        self.show(arr, probs)
        self.show_maps(a1, a2)
        self.show_graph(a1, a2, probs)
        return probs

    def attack(self):
        if self.cur is None:
            self.msg = "> draw a digit first"
            return
        eps = self.eps.get()
        adv, orig = fgsm(self.model, self.cur, eps)
        probs = self.infer(adv)
        self.msg = (f"> FGSM eps={eps:.2f} :: {orig} -> {int(probs.argmax())} "
                    f"({probs.max() * 100:.1f}%)")

    # feature maps
    def show_maps(self, a1, a2):
        m1 = a1[0].numpy() # 32 x 28 x 28
        m2 = a2[0].numpy() # 64 x 14 x 14
        # normalize each map on its own so weak filters are still visible
        m1 = m1 / (m1.max(axis=(1, 2), keepdims=True) + 1e-6)
        m2 = m2 / (m2.max(axis=(1, 2), keepdims=True) + 1e-6)
        self.img1 = ImageTk.PhotoImage(to_green(mosaic(m1, 4, 8), 2))
        self.img2 = ImageTk.PhotoImage(to_green(mosaic(m2, 8, 8), 2))
        self.fm1.config(image=self.img1)
        self.fm2.config(image=self.img2)

    # network graph
    def build_graph(self):
        self.g = tk.Canvas(self.root, width=self.gw, height=GH, bg=BG,
                           highlightthickness=1, highlightbackground=FG)
        self.g.grid(row=2, column=2, rowspan=2, padx=(0, 16), pady=12, sticky="nw")
        self.g.create_text(8, 8, text="[ NETWORK GRAPH ]", fill=FG, anchor="nw",
                           font=(FONT, 11, "bold"))

        # node positions + layer headers (columns spread over the available width)
        left_margin, right_margin = 70, 120 # right side leaves room for the output labels
        step = (self.gw - left_margin - right_margin) / (len(LAYERS) - 1)
        xs = [left_margin + i * step for i in range(len(LAYERS))]
        self.pos = []
        for li, (name, shape, shown, total) in enumerate(LAYERS):
            gap = min(60, 520 / max(shown - 1, 1))
            y0 = 380 - gap * (shown - 1) / 2
            self.pos.append([(xs[li], y0 + k * gap) for k in range(shown)])
            self.g.create_text(xs[li], 44, text=name, fill=FG, font=(FONT, 12, "bold"))
            self.g.create_text(xs[li], 62, text=shape, fill=DIM, font=(FONT, 9))
            if shown < total:
                self.g.create_text(xs[li], GH - 20, text=f"top {shown} of {total}",
                                   fill=DIM, font=(FONT, 9))

        # edges first, so the nodes are drawn on top of them
        self.edges = [] # edges[p][i][j]: node i of layer p, node j of layer p+1
        for p in range(len(LAYERS) - 1):
            grid = []
            for (x1, y1) in self.pos[p]:
                grid.append([self.g.create_line(x1, y1, x2, y2, fill=SCAN)
                             for (x2, y2) in self.pos[p + 1]])
            self.edges.append(grid)

        # nodes + small labels
        last = len(LAYERS) - 1
        self.nodes, self.tags = [], []
        for li, pts in enumerate(self.pos):
            r = 14 if li == 0 else 10
            ids, tg = [], []
            for k, (x, y) in enumerate(pts):
                ids.append(self.g.create_oval(x - r, y - r, x + r, y + r,
                                              fill=BG, outline=DIM, width=2))
                if li == last:
                    tg.append(self.g.create_text(x + r + 8, y, text=str(k), fill=DIM,
                                                 font=(FONT, 11, "bold"), anchor="w"))
                else:
                    tg.append(self.g.create_text(x - r - 8, y, text="", fill=DIM,
                                                 font=(FONT, 8), anchor="e"))
            self.nodes.append(ids)
            self.tags.append(tg)

    def show_graph(self, a1, a2, probs):
        with torch.no_grad():
            h = F.relu(self.model.fc1(F.max_pool2d(a2, 2).flatten(1)))[0].numpy() # 128
        c1 = a1[0].mean(dim=(1, 2)).numpy() # 32 values: mean activation per filter
        c2 = a2[0].mean(dim=(1, 2)).numpy() # 64

        def top(v, k):
            return sorted(int(i) for i in np.argsort(v)[-k:])

        i1, i2, i3 = top(c1, 8), top(c2, 8), top(h, 16)
        acts = [
            np.array([1.0]),
            c1[i1] / (c1.max() + 1e-6),
            c2[i2] / (c2.max() + 1e-6),
            h[i3] / (h.max() + 1e-6),
            probs,
        ]

        # edge strengths: signal strength, except FC1, OUTPUT which uses real weights
        mats = [np.outer(acts[p], acts[p + 1]) for p in range(3)]
        W = self.model.fc2.weight.detach().numpy() # 10 x 128
        mats.append(h[i3][:, None] * W[:, i3].T) # 16 x 10, signed

        for p, mat in enumerate(mats):
            mat = mat / (np.abs(mat).max() + 1e-9)
            for i, row in enumerate(mat):
                for j, s in enumerate(row):
                    a = 0.08 + 0.92 * min(abs(float(s)), 1.0) ** 0.7
                    col = shade(a) if s >= 0 else shade_neg(a)
                    self.g.itemconfig(self.edges[p][i][j], fill=col,
                                      width=2 if a > 0.6 else 1)

        for li, vec in enumerate(acts):
            for k, a in enumerate(vec):
                a = float(a)
                self.g.itemconfig(self.nodes[li][k], fill=shade(a * 0.85),
                                  outline=FG if a > 0.5 else DIM)

        for k, f in enumerate(i1):
            self.g.itemconfig(self.tags[1][k], text=f"f{f:02d}")
        for k, f in enumerate(i2):
            self.g.itemconfig(self.tags[2][k], text=f"f{f:02d}")
        for k, f in enumerate(i3):
            self.g.itemconfig(self.tags[3][k], text=f"n{f:03d}")

        best = int(probs.argmax())
        for k in range(10):
            self.g.itemconfig(self.tags[4][k], text=f"{k}  {probs[k] * 100:5.1f}%",
                              fill=FG if k == best else DIM)

    def reset_graph(self):
        for grid in self.edges:
            for row in grid:
                for e in row:
                    self.g.itemconfig(e, fill=SCAN, width=1)
        for ids in self.nodes:
            for n in ids:
                self.g.itemconfig(n, fill=BG, outline=DIM)
        for li in range(len(self.tags) - 1):
            for t in self.tags[li]:
                self.g.itemconfig(t, text="")
        for k, t in enumerate(self.tags[-1]):
            self.g.itemconfig(t, text=str(k), fill=DIM)

    # output panel
    def show(self, arr, probs):
        best = int(probs.argmax())

        for item, v in zip(self.cells, arr.flatten()):
            self.preview.itemconfig(item, fill=shade(float(v)))

        self.digit.config(text=str(best))
        self.conf.config(text=f"CONF {probs[best] * 100:.1f}%")

        self.out.config(state="normal")
        self.out.delete("1.0", "end")
        for i, p in enumerate(probs):
            n = int(round(p * 20))
            line = f"{i} {'█' * n}{'░' * (20 - n)} {p * 100:5.1f}%\n"
            self.out.insert("end", line, "best" if i == best else "")
        self.out.config(state="disabled")

        self.msg = f"> inference ok :: class={best} p={probs[best]:.3f}"

    def blink(self):
        self.cursor_on = not self.cursor_on
        self.status.config(text=self.msg + (" █" if self.cursor_on else "  "))
        self.root.after(500, self.blink)


if __name__ == "__main__":
    try: # Windows: use real pixels instead of letting Windows stretch (and crop) the window
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()