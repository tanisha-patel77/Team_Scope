# ==============================================================
#   TEAMSCOPE  ·  Employee Segmentation with K-Means (Tkinter GUI)
#   IBM HR Analytics dataset  ·  Designed & built by Tanisha Patel
# ==============================================================
#
#   Put this file in the same folder as "Employee-Attrition.csv"
#   (or "WA_Fn-UseC_-HR-Employee-Attrition.csv") and run it.
#   If neither is found, a window will ask you to pick the CSV.
#
#   Needs: pandas, numpy, scikit-learn, matplotlib
# ==============================================================

import math
import os
import random
import sys
import webbrowser
import datetime as dt
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, font as tkfont

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


APP_NAME = "TeamScope"
AUTHOR = "Tanisha Patel"
GITHUB_URL = "https://github.com/tanisha-patel77"
INITIALS = "".join(w[0] for w in AUTHOR.split())[:2].upper()
CSV_NAMES = ["Employee-Attrition.csv", "WA_Fn-UseC_-HR-Employee-Attrition.csv"]
K = 4

# ---------------- design tokens ----------------
W, H = 1280, 824
BG = "#07080c"
CARD = "#11141b"
CARD_2 = "#191d27"
HOVER = "#252a38"
BORDER = "#232836"
TEXT = "#eef1f7"
MUTED = "#8d93a4"
FAINT = "#596074"
INK = "#07080c"
ACCENT = "#7c9cff"
VIOLET = "#b18cff"
PINK = "#ff7ac6"
CYAN = "#5eead4"
AMBER = "#fbbf24"
GREEN = "#4ade80"
RED = "#f87171"
TIP_BG = "#232838"
GRAD = [ACCENT, VIOLET, PINK]
CLUSTER_COLS = [ACCENT, PINK, CYAN, AMBER, VIOLET, GREEN, "#fb923c", RED]
ICONS = ["★", "◆", "▲", "●", "■", "✚", "◉", "♦"]

FEATURES = ['Age', 'MonthlyIncome', 'JobSatisfaction',
            'EnvironmentSatisfaction', 'JobInvolvement', 'WorkLifeBalance',
            'YearsAtCompany', 'TotalWorkingYears', 'YearsInCurrentRole',
            'TrainingTimesLastYear']
SHORT = {'Age': "Age", 'MonthlyIncome': "Income", 'JobSatisfaction':
    "Job sat.", 'EnvironmentSatisfaction': "Env. sat.",
         'JobInvolvement': "Involvement", 'WorkLifeBalance': "Work-life",
         'YearsAtCompany': "Tenure", 'TotalWorkingYears': "Experience",
         'YearsInCurrentRole': "In role", 'TrainingTimesLastYear':
             "Training"}
SLIDERS = [  # feature, label, unit
    ('Age', "Age", "yrs"),
    ('MonthlyIncome', "Monthly income", "$"),
    ('YearsAtCompany', "Years at company", "yrs"),
    ('TotalWorkingYears', "Total working years", "yrs"),
    ('YearsInCurrentRole', "Years in current role", "yrs"),
    ('TrainingTimesLastYear', "Trainings last year", ""),
]
RATINGS = [
    ('JobSatisfaction', "Job satisfaction", ["Low", "Med", "High", "V.High"]),
    ('EnvironmentSatisfaction', "Environment",
     ["Low", "Med", "High", "V.High"]),
    ('JobInvolvement', "Job involvement", ["Low", "Med", "High", "V.High"]),
    ('WorkLifeBalance', "Work-life balance", ["Bad", "Good", "Better",
                                              "Best"]),
]
PRESETS = {
    "Graduate": dict(Age=23, MonthlyIncome=2600, JobSatisfaction=3,
                     EnvironmentSatisfaction=4, JobInvolvement=3,
                     WorkLifeBalance=3, YearsAtCompany=1,
                     TotalWorkingYears=1, YearsInCurrentRole=0,
                     TrainingTimesLastYear=3),
    "Unhappy": dict(Age=32, MonthlyIncome=4200, JobSatisfaction=2,
                    EnvironmentSatisfaction=1, JobInvolvement=2,
                    WorkLifeBalance=2, YearsAtCompany=3, TotalWorkingYears=7,
                    YearsInCurrentRole=2, TrainingTimesLastYear=2),
    "Loyal": dict(Age=38, MonthlyIncome=6500, JobSatisfaction=3,
                  EnvironmentSatisfaction=3, JobInvolvement=3,
                  WorkLifeBalance=3, YearsAtCompany=11, TotalWorkingYears=13,
                  YearsInCurrentRole=8, TrainingTimesLastYear=3),
    "Senior lead": dict(Age=50, MonthlyIncome=17000, JobSatisfaction=3,
                        EnvironmentSatisfaction=3, JobInvolvement=3,
                        WorkLifeBalance=3, YearsAtCompany=15,
                        TotalWorkingYears=27, YearsInCurrentRole=7,
                        TrainingTimesLastYear=2),
}

# layout (design coordinates)
GX0, GX1, GY0, GY1 = 424, 878, 146, 516        # galaxy plot area
RCX, RCY, RR = 1086, 344, 74                    # radar


# ==============================================================
#   MODEL  (same steps as the original project)
# ==============================================================

def run_model(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    X = df[FEATURES].copy()
    X = X.fillna(X.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    wcss = []
    for k in range(1, 11):
        m = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        m.fit(X_scaled)
        wcss.append(m.inertia_)

    kmeans = KMeans(n_clusters=K, init='k-means++', random_state=42,
                    n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df = df.copy()
    df['Cluster'] = clusters
    score = silhouette_score(X_scaled, clusters)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    analysis = df.groupby('Cluster')[FEATURES].mean()
    counts = df['Cluster'].value_counts().sort_index()
    attrition = (df.groupby('Cluster')['Attrition']
                 .apply(lambda s: (s == "Yes").mean())
                 if 'Attrition' in df else None)

    return {"df": df, "X": X, "scaler": scaler, "kmeans": kmeans,
            "clusters": clusters, "score": score, "pca": pca,
            "X_pca": X_pca, "wcss": wcss, "analysis": analysis,
            "counts": counts, "attrition": attrition}


def make_personas(r):
    """Give each cluster a human-friendly name and description."""
    a = r["analysis"]
    z = (a - a.mean()) / a.std(ddof=0).replace(0, 1)
    overall_income = a["MonthlyIncome"].mean()
    personas, used = {}, set()
    for c in a.index:
        row, zr = a.loc[c], z.loc[c]
        if zr["TotalWorkingYears"] > 1.0 and zr["MonthlyIncome"] > 1.0:
            name = "Seasoned Leaders"
        elif zr["YearsAtCompany"] > 0.4 and zr["YearsInCurrentRole"] > 0.4:
            name = "Loyal Core"
        elif row["EnvironmentSatisfaction"] < 2.2 or \
                row["JobSatisfaction"] < 2.2:
            name = "Disengaged Newcomers" if zr["YearsAtCompany"] < 0 \
                else "Unsettled Staff"
        elif row["EnvironmentSatisfaction"] > 3.2:
            name = "Rising Enthusiasts" if zr["YearsAtCompany"] < 0 \
                else "Happy Contributors"
        elif zr["Age"] < 0:
            name = "Early-Career Builders"
        else:
            name = "Steady Professionals"
        base, n = name, 2
        while name in used:
            name, n = f"{base} {n}", n + 1
        used.add(name)

        bits = []
        bits.append(f"around {row['Age']:.0f} years old")
        bits.append(("well above" if row["MonthlyIncome"] > overall_income
                                     * 1.4 else "above" if row["MonthlyIncome"] >
                                                           overall_income else "below") + " average pay")
        bits.append(f"{row['YearsAtCompany']:.0f} years at the company on "
                    "average")
        desc = "Typically " + ", ".join(bits) + "."
        if row["EnvironmentSatisfaction"] < 2.2:
            desc += " Notably unhappy with their work environment."
        elif row["EnvironmentSatisfaction"] > 3.2:
            desc += " Very happy with their work environment."
        personas[c] = {"name": name, "desc": desc}
    return personas


# ==============================================================
#   HELPERS
# ==============================================================

def mix(c1, c2, t):
    t = min(max(t, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def ramp(t, stops):
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def ease(t):
    return 1 - (1 - t) ** 3


def rr_points(x, y, w, h, r):
    r = max(0.5, min(r, w / 2, h / 2))
    x2, y2 = x + w, y + h
    return [x + r, y, x + r, y, x2 - r, y, x2 - r, y, x2, y, x2, y + r,
            x2, y + r, x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2,
            x2 - r, y2, x + r, y2, x + r, y2, x, y2, x, y2 - r, x, y2 - r,
            x, y + r, x, y + r, x, y]


def money(v):
    return f"${v:,.0f}"


# ==============================================================
#   APP
# ==============================================================

class TeamScope(tk.Tk):

    # ============ window & primitives ============
    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self.withdraw()
        dpi = self.winfo_fpixels("1i") / 96
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.S = max(0.55, min(dpi, sw * 0.96 / W, (sh - 90) / H))
        w, h = int(W * self.S), int(H * self.S)
        self.title(f"{APP_NAME}  ·  Employee Segmentation  ·  by {AUTHOR}")
        self.configure(bg=BG)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 30)}")
        self.resizable(False, False)
        self.cv = tk.Canvas(self, width=w, height=h, bg=BG,
                            highlightthickness=0)
        self.cv.pack(fill="both", expand=True)

        families = set(tkfont.families())
        self.family = next((f for f in (
            "Segoe UI Variable Display", "Segoe UI", "SF Pro Display",
            "Helvetica Neue", "Inter", "Helvetica", "Arial")
                            if f in families), "TkDefaultFont")
        self._fonts = {}
        self._anims = {}
        self.ready = False
        self.frame = 0
        self.drag = None
        self.focus = None
        self.pred = None
        self.star = None

        self.deiconify()
        self.draw_background()
        self.make_particles()
        self.tick()
        self.after(80, self.splash)

    def P(self, *v):
        return [x * self.S for x in v]

    def F(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(
                family=self.family, size=-max(1, round(size * self.S)),
                weight="bold" if bold else "normal")
        return self._fonts[key]

    def measure(self, text, size, bold=False):
        return self.F(size, bold).measure(text) / self.S

    def fit(self, text, size, bold, width):
        if self.measure(text, size, bold) <= width:
            return text
        while text and self.measure(text + "…", size, bold) > width:
            text = text[:-1]
        return text + "…"

    def rr(self, x, y, w, h, r, fill="", outline="", width=1, tags=()):
        return self.cv.create_polygon(
            self.P(*rr_points(x, y, w, h, r)), smooth=True, splinesteps=10,
            fill=fill, outline=outline,
            width=width * self.S if outline else 0, tags=tags)

    def poly(self, pts, fill, tags=(), outline="", width=1, smooth=False):
        return self.cv.create_polygon(self.P(*pts), fill=fill, tags=tags,
                                      outline=outline, smooth=smooth,
                                      width=width * self.S if outline else 0)

    def tx(self, x, y, text, size=12, bold=False, fill=TEXT, anchor="nw",
           tags=(), width=None):
        kw = {"width": width * self.S} if width else {}
        return self.cv.create_text(x * self.S, y * self.S, text=text,
                                   font=self.F(size, bold), fill=fill,
                                   anchor=anchor, tags=tags, **kw)

    def gtext(self, x, y, text, size, bold, colours, tags=(), anchor="w"):
        total = self.measure(text, size, bold)
        x0 = (x - total / 2 if anchor == "center" else
              x - total if anchor == "e" else x)
        n = max(1, len(text) - 1)
        for i, ch in enumerate(text):
            if ch != " ":
                self.tx(x0 + self.measure(text[:i], size, bold), y, ch, size,
                        bold, ramp(i / n, colours), "w", tags)
        return total

    def ln(self, pts, fill, width=1, tags=(), dash=None, **kw):
        if dash:
            kw["dash"] = dash
        kw.setdefault("capstyle", "round")
        return self.cv.create_line(self.P(*pts), fill=fill,
                                   width=width * self.S, tags=tags,
                                   joinstyle="round", **kw)

    def gline(self, x0, x1, y, colours, width, tags=(), steps=30):
        ids = []
        for i in range(steps):
            a = x0 + (x1 - x0) * i / steps
            b = x0 + (x1 - x0) * (i + 1) / steps
            ids.append(self.ln([a, y, b + 0.6, y],
                               ramp(i / (steps - 1), colours), width, tags,
                               capstyle="butt"))
        return ids

    def ov(self, cx, cy, r, fill="", outline="", width=1, tags=(), ry=None):
        ry = r if ry is None else ry
        return self.cv.create_oval(
            self.P(cx - r, cy - ry, cx + r, cy + ry), fill=fill,
            outline=outline, width=width * self.S if outline else 0,
            tags=tags)

    def arc(self, cx, cy, r, start, extent, color, width, tags=()):
        return self.cv.create_arc(
            self.P(cx - r, cy - r, cx + r, cy + r), start=start,
            extent=extent, style="arc", outline=color, width=width * self.S,
            tags=tags)

    def glow_dot(self, x, y, r, colour, tags, layers=4, spread=1.6,
                 base=CARD):
        for k in range(layers, 0, -1):
            self.ov(x, y, r * (1 + spread * k / layers),
                    fill=mix(base, colour, 0.1 + 0.09 * (layers - k)),
                    tags=tags)
        self.ov(x, y, r, fill=colour, tags=tags)

    def caps(self, x, y, text, tags, anchor="w", fill=MUTED):
        return self.tx(x, y, text.upper(), 9, True, fill, anchor, tags)

    def animate(self, name, frames, fn, done=None, delay=16):
        if name in self._anims:
            self.after_cancel(self._anims.pop(name))

        def step(i=1):
            fn(ease(i / frames))
            if i < frames:
                self._anims[name] = self.after(delay, step, i + 1)
            else:
                self._anims.pop(name, None)
                if done:
                    done()
        step()

    def bubble(self, x, y, lines, tags, colour, x_min=0, x_max=W):
        w = max(self.measure(lines[0], 11, True),
                *(self.measure(s, 9.5) for s in lines[1:])) + 34
        h = 22 + 15 * len(lines[1:])
        x0 = min(max(x - w / 2, x_min), x_max - w)
        y0 = y - h - 10
        if y0 < GY0 - 30:
            y0 = y + 14
        self.rr(x0, y0, w, h, 9, fill=TIP_BG, outline=BORDER, tags=tags)
        self.ov(x0 + 13, y0 + 12, 4, fill=colour, tags=tags)
        self.tx(x0 + 23, y0 + 12, lines[0], 11, True, TEXT, "w", tags)
        for i, s in enumerate(lines[1:]):
            self.tx(x0 + 23, y0 + 27 + i * 15, s, 9.5, False, MUTED, "w",
                    tags)

    def card(self, x, y, w, h, tag, title=None):
        self.rr(x + 2, y + 6, w, h, 18, fill="#030405", tags=tag)
        self.rr(x, y, w, h, 18, fill=CARD, outline=BORDER, tags=tag)
        ids = self.gline(x + 22, x + w - 22, y + 0.8, GRAD, 1.6, tag, 24)
        for i, item in enumerate(ids):
            fade = 1 - abs(i / (len(ids) - 1) - 0.5) * 2
            self.cv.itemconfig(item, fill=mix(BORDER, self.cv.itemcget(
                item, "fill"), 0.25 + 0.75 * fade))
        if title:
            self.caps(x + 24, y + 24, title, tag)

    def draw_background(self):
        self.cv.create_rectangle(0, 0, W * self.S, H * self.S, fill=BG,
                                 width=0, tags="bg")
        for cx, cy, R, col, st in ((100, 0, 640, "#1b2860", .85),
                                   (1280, 840, 620, "#3a1a4a", .7)):
            for i in range(44):
                t = i / 43
                r = R * (1 - t)
                if r > 2:
                    self.ov(cx, cy, r, fill=mix(BG, col, st * t ** 1.7),
                            tags="bg")

    def make_particles(self, n=55):
        self.particles = []
        for _ in range(n):
            x, y = random.uniform(0, W), random.uniform(0, H)
            c = mix(BG, random.choice((ACCENT, VIOLET, PINK, TEXT)),
                    random.uniform(.25, .65))
            item = self.ov(x, y, random.choice((.8, 1, 1.3, 1.7)), fill=c,
                           tags="particle")
            self.particles.append([item, y, random.uniform(.12, .45)])
        self.cv.tag_raise("particle", "bg")

    def logo(self, x, y, s, tags):
        self.rr(x, y, s, s, s * .3, fill=ACCENT, tags=tags)
        self.rr(x + s * .42, y, s * .58, s, s * .3, fill=VIOLET, tags=tags)
        for i in range(8):
            self.rr(x + s * (.3 + i * .03), y, s * .05, s, 0,
                    fill=ramp(i / 7, [ACCENT, VIOLET]), tags=tags)
        # four clustered groups of people-dots
        for (px, py), col in zip(((.32, .34), (.68, .34), (.32, .68),
                                  (.68, .68)), (INK, INK, INK, INK)):
            self.ov(x + px * s, y + py * s, s * .12, fill="#ffffff",
                    tags=tags)
            self.ov(x + px * s, y + py * s, s * .055, fill=VIOLET, tags=tags)

    def github_logo(self, cx, cy, r, tags):
        self.ov(cx, cy, r, fill=TEXT, tags=tags)
        self.poly([cx - r * .55, cy - r * .2, cx - r * .5, cy - r * .78,
                   cx - r * .15, cy - r * .45, cx + r * .15, cy - r * .45,
                   cx + r * .5, cy - r * .78, cx + r * .55, cy - r * .2,
                   cx + r * .5, cy + r * .3, cx + r * .2, cy + r * .5,
                   cx + r * .2, cy + r * .95, cx - r * .2, cy + r * .95,
                   cx - r * .2, cy + r * .5, cx - r * .5, cy + r * .3],
                  CARD_2, tags)

    # ============ splash: a galaxy forming ============
    def splash(self):
        T, cx, cy = "splash", W / 2, 260
        self.orbit = []
        for i in range(220):
            c = i % 4
            ang = random.uniform(0, 2 * math.pi)
            rad = random.uniform(30, 150)
            item = self.ov(cx, cy, random.uniform(1, 2.4),
                           fill=mix(BG, CLUSTER_COLS[c], random.uniform(.5, 1)),
                           tags=T)
            home = (c * math.pi / 2 + math.pi / 4)
            self.orbit.append([item, ang, rad, c, home,
                               random.uniform(.008, .02)])
        self.logo(cx - 30, cy - 30, 60, T)
        self.gtext(cx, cy + 190, APP_NAME, 48, True, [TEXT, ACCENT, VIOLET],
                   T, "center")
        self.tx(cx, cy + 232, "Employee segmentation with K-Means clustering",
                15, False, MUTED, "center", T)
        self.caps(cx, cy + 270, "A machine learning project by", T, "center",
                  FAINT)
        self.type_name(0)
        self.bar_segs = self.gline(cx - 200, cx + 200, cy + 362, GRAD, 4, T,
                                   60)
        bgl = self.ln([cx - 200, cy + 362, cx + 200, cy + 362], CARD_2, 4, T)
        self.cv.tag_lower(bgl, self.bar_segs[0])
        for s in self.bar_segs:
            self.cv.itemconfig(s, state="hidden")
        self.status = self.tx(cx, cy + 380, "", 11, False, MUTED, "n", T)
        self.bar_frac = 0.0
        self.converge = 0.0
        self.spin_splash()
        self.run_steps([("Loading the IBM HR dataset", None),
                        ("Scaling 10 employee features", None),
                        ("Testing K = 1 to 10 with the elbow method", None),
                        ("Clustering employees with K-Means",
                         self.step_model),
                        ("Projecting the galaxy with PCA", None)], 0)

    def type_name(self, i):
        self.cv.delete("splashname")
        if i:
            self.gtext(W / 2, 574, AUTHOR[:i] + ("|" if i < len(AUTHOR)
                                                 else ""), 24, True, GRAD,
                       ("splash", "splashname"), "center")
        if i < len(AUTHOR):
            self.after(70, self.type_name, i + 1)

    def spin_splash(self):
        if not self.cv.find_withtag("splash"):
            return
        cx, cy = W / 2, 260
        for o in self.orbit:
            item, ang, rad, c, home, sp = o
            o[1] = ang + sp
            # dots drift towards their cluster as loading progresses
            hx = cx + 95 * math.cos(home) * self.converge
            hy = cy + 95 * math.sin(home) * self.converge
            r = rad * (1 - 0.65 * self.converge)
            x = hx + r * math.cos(o[1])
            y = hy + r * math.sin(o[1]) * 0.85
            cur = self.cv.coords(item)
            rr_ = (cur[2] - cur[0]) / 2
            self.cv.coords(item, x * self.S - rr_, y * self.S - rr_,
                           x * self.S + rr_, y * self.S + rr_)
        self.after(16, self.spin_splash)

    def run_steps(self, steps, i):
        msg, fn = steps[i]
        self.cv.itemconfig(self.status, text=msg + "…")

        def work():
            try:
                if fn:
                    fn()
            except Exception as exc:
                messagebox.showerror("Something went wrong", str(exc))
                self.destroy()
                return
            start, end = self.bar_frac, (i + 1) / len(steps)

            def bar(t):
                self.bar_frac = start + (end - start) * t
                self.converge = self.bar_frac
                k = int(len(self.bar_segs) * self.bar_frac)
                for j, s in enumerate(self.bar_segs):
                    self.cv.itemconfig(s, state="normal" if j < k else "hidden")

            nxt = ((lambda: self.run_steps(steps, i + 1)) if i + 1 < len(steps)
                   else (lambda: self.after(500, self.start_dashboard)))
            self.animate("bar", 26, bar, nxt)

        self.after(260, work)

    def step_model(self):
        self.r = run_model(self.csv_path)
        self.personas = make_personas(self.r)
        X = self.r["X"]
        self.mins, self.maxs = X.min(), X.max()
        self.values = {f: float(round(X[f].median())) for f in FEATURES}
        print(f"Clustering done  |  silhouette {self.r['score']:.4f}")

    # ============ dashboard ============
    def start_dashboard(self):
        self.cv.delete("splash")
        self.build_header()
        self.build_inputs()
        self.build_galaxy()
        self.build_result()
        self.build_personas()
        self.build_quality()
        self.build_footer()
        self.bind_events()
        self.slide_in(["hdr", "c0", "c1", "c2", "c3", "c4", "ftr"],
                      self.on_ready)

    def slide_in(self, tags, done, dist=30, frames=20, stagger=3):
        off = {t: dist for t in tags}
        for t in tags:
            self.cv.move(t, 0, dist * self.S)
        total = frames + stagger * (len(tags) - 1)

        def step(i=1):
            for k, t in enumerate(tags):
                local = min(max((i - k * stagger) / frames, 0), 1)
                new = dist * (1 - ease(local))
                self.cv.move(t, 0, (new - off[t]) * self.S)
                off[t] = new
            if i < total:
                self.after(16, step, i + 1)
            else:
                done()
        step()

    def build_header(self):
        T = "hdr"
        self.logo(24, 22, 52, T)
        self.gtext(90, 38, APP_NAME, 26, True, [TEXT, ACCENT, VIOLET], T)
        tw = self.measure(APP_NAME, 26, True)
        self.tx(98 + tw, 41, "Employee Segmentation", 13, True, MUTED, "w", T)
        self.tx(91, 64, f"{len(self.r['df']):,} IBM employees grouped into "
                        f"{K} segments with K-Means  ·  adjust a profile to see where "
                        "it lands", 11.5, False, FAINT, "w", T)

        name_w = max(self.measure(AUTHOR, 14, True),
                     self.measure("CRAFTED BY", 9, True))
        gh_w = self.measure("GitHub", 11, True) + 58
        pw = 12 + 36 + 12 + name_w + 18 + gh_w
        px = W - 24 - pw
        G = (T, "github", "click")
        badge = self.rr(px, 22, pw, 52, 26, fill=CARD, outline=BORDER, tags=G)
        for i in range(36):
            self.arc(px + 32, 48, 18, i * 10, 10.6,
                     ramp(i / 35, GRAD + [ACCENT]), 3, G)
        self.ov(px + 32, 48, 14, fill=CARD_2, tags=G)
        self.gtext(px + 32, 48, INITIALS, 12, True, [ACCENT, PINK], G,
                   "center")
        self.tx(px + 62, 31, "CRAFTED BY", 9, True, FAINT, "nw", G)
        self.gtext(px + 62, 55, AUTHOR, 14, True, [TEXT, ACCENT, VIOLET], G)
        gx = px + pw - gh_w
        self.ln([gx, 32, gx, 64], BORDER, 1, G)
        gh_bg = self.rr(gx + 8, 33, gh_w - 16, 30, 15, fill=CARD_2, tags=G)
        self.github_logo(gx + 26, 48, 8, G)
        gh_txt = self.tx(gx + 39, 48, "GitHub", 11, True, TEXT, "w", G)
        self.tx(gx + gh_w - 16, 44, "↗", 9, True, MUTED, "e", G)

        def hover(on):
            self.cv.itemconfig(badge, outline=ACCENT if on else BORDER)
            self.cv.itemconfig(gh_bg, fill=HOVER if on else CARD_2)
            self.cv.itemconfig(gh_txt, fill=ACCENT if on else TEXT)
            self.cv.delete("ghtip")
            if on:
                tip = GITHUB_URL.replace("https://", "")
                tw2 = self.measure(tip, 10, True) + 22
                self.rr(W - 24 - tw2, 80, tw2, 22, 8, fill=TIP_BG,
                        outline=BORDER, tags="ghtip")
                self.tx(W - 24 - tw2 / 2, 91, tip, 10, True, TEXT, "center",
                        "ghtip")
        self.cv.tag_bind("github", "<Button-1>",
                         lambda e: webbrowser.open(GITHUB_URL))
        self.cv.tag_bind("github", "<Enter>", lambda e: hover(True))
        self.cv.tag_bind("github", "<Leave>", lambda e: hover(False))

        label = f"K-Means  ·  k = {K}  ·  {len(self.r['df']):,} employees"
        cw = self.measure(label, 10.5, True) + 46
        sx = px - cw - 12
        self.rr(sx, 32, cw, 32, 16, fill=CARD, outline=BORDER, tags=T)
        self.ov(sx + 18, 48, 4, fill=GREEN, tags=(T, "onlinedot"))
        self.tx(sx + 30, 48, label, 10.5, True, TEXT, "w", T)

    # ---------- inputs ----------
    def build_inputs(self):
        T = ("c0",)
        self.card(24, 96, 360, 700, "c0", "Employee profile")
        self.tx(360, 120, "↺ Reset", 10.5, True, ACCENT, "e",
                T + ("reset", "click"))
        self.cv.tag_bind("reset", "<Button-1>", lambda e: self.reset())

        self.caps(48, 146, "Quick presets", T, fill=FAINT)
        x = 48
        for name in PRESETS:
            w = self.measure(name, 10, True) + 22
            tag = f"pre_{name.replace(' ', '_')}"
            bg = self.rr(x, 158, w, 26, 13, fill=CARD_2, outline=BORDER,
                         tags=T + (tag, "click"))
            self.tx(x + w / 2, 171, name, 10, True, TEXT, "center",
                    T + (tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, n=name: self.apply_preset(n))
            self.cv.tag_bind(tag, "<Enter>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=HOVER))
            self.cv.tag_bind(tag, "<Leave>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=CARD_2))
            x += w + 6

        self.sliders = {}
        y = 206
        for f, label, unit in SLIDERS:
            self.tx(48, y, label, 11, True, MUTED, "w", T)
            val = self.tx(360, y, "", 12, True, TEXT, "e", T)
            x0, x1 = 50, 358
            segs = self.gline(x0, x1, y + 22, [CYAN, ACCENT, VIOLET, PINK],
                              5, T, 40)
            cols = [self.cv.itemcget(s, "fill") for s in segs]
            self.tx(x0, y + 34, self.fmt(f, self.mins[f]), 8.5, False, FAINT,
                    "nw", T)
            self.tx(x1, y + 34, self.fmt(f, self.maxs[f]), 8.5, False, FAINT,
                    "ne", T)
            self.sliders[f] = {"y": y + 22, "x0": x0, "x1": x1, "segs": segs,
                               "cols": cols, "val": val}
            y += 58

        self.caps(48, y + 4, "Satisfaction & engagement", T, fill=FAINT)
        y += 24
        self.ratings = {}
        for f, label, names in RATINGS:
            self.tx(48, y + 15, label, 11, True, MUTED, "w", T)
            pills = []
            pw = 46
            for i, nm in enumerate(names):
                x = 360 - (4 - i) * (pw + 4) + 4
                tag = f"rate_{f}_{i}"
                bg = self.rr(x, y + 2, pw, 26, 8, fill=CARD_2,
                             tags=T + (tag, "click"))
                t = self.tx(x + pw / 2, y + 15, nm, 9.5, True, MUTED,
                            "center", T + (tag, "click"))
                pills.append((bg, t))
                self.cv.tag_bind(tag, "<Button-1>",
                                 lambda e, f=f, v=i + 1: self.set_value(f, v))
            self.ratings[f] = pills
            y += 36
        self.tx(204, 782, "drag the sliders · the star moves live", 9.5,
                False, FAINT, "center", T)

    def fmt(self, f, v):
        if f == "MonthlyIncome":
            return money(v)
        return f"{v:.0f}"

    # ---------- galaxy ----------
    def build_galaxy(self):
        T = "c1"
        self.card(400, 96, 494, 444, T, "Employee galaxy")
        pca = self.r["pca"]
        var = pca.explained_variance_ratio_
        self.tx(870, 120, f"PCA map  ·  shows {sum(var) * 100:.0f}% of the "
                          "variation", 9, False, FAINT, "e", T)
        xp = self.r["X_pca"]
        pad = 0.06
        self.px0, self.px1 = xp[:, 0].min(), xp[:, 0].max()
        self.py0, self.py1 = xp[:, 1].min(), xp[:, 1].max()
        dx, dy = self.px1 - self.px0, self.py1 - self.py0
        self.px0 -= dx * pad
        self.px1 += dx * pad
        self.py0 -= dy * pad
        self.py1 += dy * pad
        # faint grid
        for i in range(1, 6):
            x = GX0 + (GX1 - GX0) * i / 6
            self.ln([x, GY0, x, GY1], mix(CARD, CYAN, .05), 1, T)
        for i in range(1, 5):
            y = GY0 + (GY1 - GY0) * i / 5
            self.ln([GX0, y, GX1, y], mix(CARD, CYAN, .05), 1, T)
        self.tx(GX1, GY1 + 12, f"Principal component 1  ({var[0] * 100:.0f}%)",
                8.5, False, FAINT, "e", T)
        self.tx(GX0, GY0 - 10, f"Principal component 2  ({var[1] * 100:.0f}%)",
                8.5, False, FAINT, "w", T)

        cl = self.r["clusters"]
        sx = GX0 + (GX1 - GX0) * (xp[:, 0] - self.px0) / (self.px1 - self.px0)
        sy = GY1 - (GY1 - GY0) * (xp[:, 1] - self.py0) / (self.py1 - self.py0)
        self.screen = np.c_[sx, sy]
        # nebulae
        for c in range(K):
            m = cl == c
            cx, cy = sx[m].mean(), sy[m].mean()
            rx, ry = sx[m].std() * 1.6, sy[m].std() * 1.6
            for k in range(5, 0, -1):
                self.ov(cx, cy, rx * k / 5 + 8, fill=mix(
                    CARD, CLUSTER_COLS[c], 0.025 * (6 - k)), tags=T,
                        ry=ry * k / 5 + 8)
        order = np.random.default_rng(1).permutation(len(sx))
        for i in order:
            c = cl[i]
            self.ov(sx[i], sy[i], 2.1, fill=mix(CARD, CLUSTER_COLS[c], .8),
                    tags=(T, "dot", f"cl{c}"))
        # centroids
        cent = pca.transform(self.r["kmeans"].cluster_centers_)
        self.centroids = {}
        placed = []
        for c in range(K):
            x = GX0 + (GX1 - GX0) * (cent[c, 0] - self.px0) / \
                (self.px1 - self.px0)
            y = GY1 - (GY1 - GY0) * (cent[c, 1] - self.py0) / \
                (self.py1 - self.py0)
            self.centroids[c] = (x, y)
            col = CLUSTER_COLS[c]
            self.glow_dot(x, y, 7, col, (T, "cent"), layers=4, spread=1.8)
            self.ov(x, y, 3, fill="#ffffff", tags=(T, "cent"))
            name = self.personas[c]["name"]
            w = self.measure(name, 9.5, True) + 30
            lx = min(max(x - w / 2, GX0), GX1 - w)
            for dy_ in (-34, 14, -60, 40, -86, 66, -112, 92):
                ly = y + dy_
                box = (lx - 3, ly - 3, lx + w + 3, ly + 25)
                if GY0 - 6 <= ly <= GY1 - 22 and not any(
                        box[0] < b[2] and b[0] < box[2] and box[1] < b[3]
                        and b[1] < box[3] for b in placed):
                    break
            placed.append(box)
            if abs(ly - y) > 40:
                self.ln([x, y, x, ly + (22 if ly < y else 0)],
                        mix(CARD, col, .6), 1, (T, "cent"))
            tag = f"lab{c}"
            self.rr(lx, ly, w, 22, 11, fill=mix(CARD, col, .18),
                    outline=mix(CARD, col, .55), tags=(T, "cent", tag,
                                                       "click"))
            self.tx(lx + 13, ly + 11, ICONS[c], 9, True, col, "center",
                    (T, "cent", tag, "click"))
            self.tx(lx + 22, ly + 11, name, 9.5, True, TEXT, "w",
                    (T, "cent", tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, c=c: self.set_focus(c))

    # ---------- result ----------
    def build_result(self):
        T = "c2"
        self.card(910, 96, 346, 444, T, "Predicted segment")

    def build_personas(self):
        T = "c3"
        self.card(400, 556, 600, 240, T, "The four segments")
        self.tx(976, 580, "click to highlight in the galaxy", 9, False, FAINT,
                "e", T)
        a, counts = self.r["analysis"], self.r["counts"]
        att = self.r["attrition"]
        n_total = counts.sum()
        cw = (552 - 3 * 8) / 4
        inc_max = a["MonthlyIncome"].max()
        ten_max = a["YearsAtCompany"].max()
        self.persona_bg = {}
        for c in range(K):
            x, y = 424 + c * (cw + 8), 598
            col = CLUSTER_COLS[c]
            tag = f"pcard{c}"
            G = (T, tag, "click")
            bg = self.rr(x, y, cw, 182, 14, fill=CARD_2, outline=BORDER,
                         tags=G)
            self.persona_bg[c] = bg
            self.rr(x, y, cw, 4, 2, fill=col, tags=G)
            self.ov(x + 22, y + 26, 11, fill=mix(CARD_2, col, .2), tags=G)
            self.tx(x + 22, y + 26, ICONS[c], 10, True, col, "center", G)
            self.tx(x + 40, y + 20, f"CLUSTER {c}", 8.5, True, FAINT, "w", G)
            self.tx(x + 40, y + 33, f"{counts[c]:,} people  ·  "
                                    f"{counts[c] / n_total * 100:.0f}%", 8.5, False, MUTED,
                    "w", G)
            self.tx(x + 12, y + 46, self.personas[c]["name"], 11, True, TEXT,
                    "nw", G, width=cw - 20)
            rows = [("Avg income", a.loc[c, "MonthlyIncome"] / inc_max,
                     money(a.loc[c, "MonthlyIncome"])),
                    ("Avg tenure", a.loc[c, "YearsAtCompany"] / ten_max,
                     f"{a.loc[c, 'YearsAtCompany']:.1f} yrs"),
                    ("Env. satisfaction", (a.loc[c,
                    "EnvironmentSatisfaction"]
                                           - 1) / 3,
                     f"{a.loc[c, 'EnvironmentSatisfaction']:.2f} / 4")]
            yy = y + 90
            for lab, frac, txt in rows:
                self.tx(x + 12, yy, lab, 8.5, False, FAINT, "w", G)
                self.tx(x + cw - 12, yy, txt, 8.5, True, TEXT, "e", G)
                self.rr(x + 12, yy + 8, cw - 24, 5, 2.5, fill=BORDER, tags=G)
                self.rr(x + 12, yy + 8, max(5, (cw - 24) * frac), 5, 2.5,
                        fill=col, tags=G)
                yy += 21
            if att is not None:
                rate = att[c]
                ac = RED if rate > 0.2 else AMBER if rate > 0.12 else GREEN
                self.rr(x + 12, y + 154, cw - 24, 20, 10,
                        fill=mix(CARD_2, ac, .15), tags=G)
                self.tx(x + cw / 2, y + 164, f"{rate * 100:.0f}% left the "
                                             "company", 9, True, mix(TEXT, ac, .5), "center", G)
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, c=c: self.set_focus(c))

    def build_quality(self):
        T = "c4"
        r = self.r
        self.card(1016, 556, 240, 240, T, "Model quality")
        s = r["score"]
        cx, cy, rad = 1074, 640, 34
        n = 50
        for i in range(n):
            self.arc(cx, cy, rad, 180 - i * 3.6, -3.9, CARD_2, 9, T)
        frac = (s + 1) / 2
        k = int(n * frac)
        for i in range(k):
            self.arc(cx, cy, rad, 180 - i * 3.6, -3.9,
                     ramp(i / (n - 1), [RED, AMBER, GREEN]), 9, T)
        self.tx(cx, cy - 6, f"{s:.2f}", 15, True, TEXT, "center", T)
        self.tx(cx, cy + 10, "silhouette", 8.5, False, MUTED, "center", T)
        self.tx(cx - rad, cy + 22, "−1", 8, False, FAINT, "center", T)
        self.tx(cx + rad, cy + 22, "+1", 8, False, FAINT, "center", T)
        verdict = ("Clear, well-separated groups" if s > 0.5 else
                   "Reasonable separation" if s > 0.25 else
                   "Groups overlap, which is common with people data")
        self.tx(1122, 612, verdict, 9.5, True, TEXT, "nw", T, width=122)
        var = sum(r["pca"].explained_variance_ratio_) * 100
        self.tx(1122, 656, f"The map shows {var:.0f}% of the variation",
                9, False, MUTED, "nw", T, width=122)

        # elbow mini chart
        self.caps(1040, 696, "Elbow method  ·  WCSS", T, fill=FAINT)
        wc = r["wcss"]
        x0, x1, y0, y1 = 1044, 1232, 712, 772
        mx, mn = max(wc), min(wc)
        pts = []
        for i, v in enumerate(wc):
            x = x0 + (x1 - x0) * i / 9
            y = y1 - (y1 - y0) * (v - mn) / (mx - mn)
            pts.append((x, y))
        self.ln([c for p in pts for c in p], mix(CARD, ACCENT, .35), 5, T)
        self.ln([c for p in pts for c in p], ACCENT, 1.8, T)
        for i, (x, y) in enumerate(pts):
            if i + 1 == K:
                self.glow_dot(x, y, 4, PINK, T, layers=3)
                self.tx(x + 8, y - 6, f"k = {K} chosen", 8.5, True, PINK,
                        "w", T)
            else:
                self.ov(x, y, 2, fill=ACCENT, tags=T)
        self.tx(x0, y1 + 10, "1", 8, False, FAINT, "center", T)
        self.tx(x1, y1 + 10, "10", 8, False, FAINT, "center", T)

    def build_footer(self):
        T = "ftr"
        x = 26
        yr = f"© {dt.date.today().year} "
        self.tx(x, 810, yr, 9.5, False, FAINT, "w", T)
        x += self.measure(yr, 9.5) + 2
        self.gtext(x, 810, AUTHOR, 9.5, True, GRAD, T)
        x += self.measure(AUTHOR, 9.5, True) + 6
        part = f"·  {APP_NAME}  ·  K-Means clustering (k = {K})  ·"
        self.tx(x, 810, part, 9.5, False, FAINT, "w", T)
        x += self.measure(part + " ", 9.5) + 4
        self.tx(x, 810, GITHUB_URL.replace("https://", "") + " ↗", 9.5, True,
                ACCENT, "w", (T, "ghlink", "click"))
        self.cv.tag_bind("ghlink", "<Button-1>",
                         lambda e: webbrowser.open(GITHUB_URL))
        self.tx(1254, 810, "Dataset: IBM HR Analytics Employee Attrition & "
                           "Performance", 9.5, False, FAINT, "e", T)

    # ============ live layer ============
    def on_ready(self):
        self.ready = True
        self.refresh_inputs()
        self.predict(animate=True)

    def refresh_inputs(self):
        self.cv.delete("knob")
        for f, s in self.sliders.items():
            v = self.values[f]
            frac = (v - self.mins[f]) / max(self.maxs[f] - self.mins[f], 1e-9)
            k = int(round(len(s["segs"]) * frac))
            for i, seg in enumerate(s["segs"]):
                self.cv.itemconfig(seg, fill=s["cols"][i] if i < k else CARD_2)
            x = s["x0"] + (s["x1"] - s["x0"]) * frac
            col = s["cols"][max(0, k - 1)]
            self.glow_dot(x, s["y"], 8, col, ("c0", "knob"), layers=3,
                          spread=1.2)
            self.ov(x, s["y"], 5, fill=TEXT, tags=("c0", "knob"))
            unit = dict((a, c) for a, _, c in SLIDERS)[f]
            txt = self.fmt(f, v) + (f" {unit}" if unit and unit != "$"
                                    else "")
            self.cv.itemconfig(s["val"], text=txt)
        for f, pills in self.ratings.items():
            v = int(self.values[f])
            for i, (bg, t) in enumerate(pills):
                on = i + 1 == v
                col = ramp(i / 3, [RED, AMBER, CYAN, GREEN])
                self.cv.itemconfig(bg, fill=col if on else CARD_2)
                self.cv.itemconfig(t, fill=INK if on else MUTED)

    def predict(self, animate=False):
        new = pd.DataFrame([self.values], columns=FEATURES)
        scaled = self.r["scaler"].transform(new)
        c = int(self.r["kmeans"].predict(scaled)[0])
        p = self.r["pca"].transform(scaled)[0]
        x = GX0 + (GX1 - GX0) * (p[0] - self.px0) / (self.px1 - self.px0)
        y = GY1 - (GY1 - GY0) * (p[1] - self.py0) / (self.py1 - self.py0)
        x = min(max(x, GX0 + 4), GX1 - 4)
        y = min(max(y, GY0 + 4), GY1 - 4)
        changed = c != self.pred
        self.pred = c
        self.draw_result(c, changed)
        start = self.star or (x, y)

        def move(t):
            self.star = (start[0] + (x - start[0]) * t,
                         start[1] + (y - start[1]) * t)
            self.draw_star()
        self.animate("star", 22 if animate or changed else 10, move)

    def draw_star(self):
        self.cv.delete("star")
        x, y = self.star
        c = self.pred
        col = CLUSTER_COLS[c]
        cx, cy = self.centroids[c]
        T = ("c1", "star")
        self.ln([x, y, cx, cy], mix(CARD, col, .8), 1.5, T, dash=(4, 3))
        self.pulse = self.ov(x, y, 10, outline=TEXT, width=1.5, tags=T)
        for g in range(4, 0, -1):
            self.ov(x, y, 6 + g * 4, fill=mix(CARD, col, .1 + .08 * (5 - g)),
                    tags=T)
        r1, r2 = 11, 3.5
        pts = []
        for i in range(8):
            a = math.pi / 4 * i - math.pi / 2
            r_ = r1 if i % 2 == 0 else r2
            pts += [x + r_ * math.cos(a), y + r_ * math.sin(a)]
        self.poly(pts, "#ffffff", T)
        self.ov(x, y, 2.5, fill=col, tags=T)
        label = "This employee"
        w = self.measure(label, 9.5, True) + 18
        lx = min(max(x - w / 2, GX0), GX1 - w)
        ly = y + 16 if y + 40 < GY1 else y - 38
        self.rr(lx, ly, w, 20, 10, fill="#ffffff", tags=T)
        self.tx(lx + w / 2, ly + 10, label, 9.5, True, INK, "center", T)
        self.cv.tag_raise("star")
        self.cv.tag_raise("hover")

    def draw_result(self, c, changed):
        self.cv.delete("res")
        T = ("c2", "res")
        col = CLUSTER_COLS[c]
        per = self.personas[c]
        a = self.r["analysis"]
        counts = self.r["counts"]

        # badge
        for g in range(4, 0, -1):
            self.ov(962, 172, 22 + g * 5, fill=mix(CARD, col, .06 * (5 - g)),
                    tags=T)
        self.ov(962, 172, 22, fill=col, tags=T)
        self.tx(962, 171, ICONS[c], 18, True, INK, "center", T)
        self.tx(998, 156, f"CLUSTER {c}  ·  {counts[c]:,} EMPLOYEES  ·  "
                          f"{counts[c] / counts.sum() * 100:.0f}%", 8.5, True, FAINT,
                "w", T)
        self.gtext(998, 180, self.fit(per["name"], 19, True, 250), 19, True,
                   [TEXT, mix(TEXT, col, .8)], T)
        self.tx(934, 206, per["desc"], 10, False, MUTED, "nw", T, width=300)

        # radar chart: employee vs segment average
        n = len(FEATURES)
        rng = (self.maxs - self.mins).replace(0, 1)
        emp = [(self.values[f] - self.mins[f]) / rng[f] for f in FEATURES]
        seg = [(a.loc[c, f] - self.mins[f]) / rng[f] for f in FEATURES]
        angs = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
        for ring in (0.25, 0.5, 0.75, 1.0):
            pts = [c2 for ag in angs for c2 in
                   (RCX + RR * ring * math.cos(ag),
                    RCY + RR * ring * math.sin(ag))]
            self.poly(pts, "", T, outline=mix(CARD, TEXT, .08 if ring < 1
            else .16), width=1)
        for i, ag in enumerate(angs):
            self.ln([RCX, RCY, RCX + RR * math.cos(ag),
                     RCY + RR * math.sin(ag)], mix(CARD, TEXT, .08), 1, T)
            lx = RCX + (RR + 16) * math.cos(ag)
            ly = RCY + (RR + 12) * math.sin(ag)
            anchor = ("center" if abs(math.cos(ag)) < 0.3 else
                      "w" if math.cos(ag) > 0 else "e")
            self.tx(lx, ly, SHORT[FEATURES[i]], 8.5, True, FAINT, anchor, T)

        def shape(vals):
            return [c2 for v, ag in zip(vals, angs) for c2 in
                    (RCX + RR * max(.04, min(v, 1)) * math.cos(ag),
                     RCY + RR * max(.04, min(v, 1)) * math.sin(ag))]
        self.poly(shape(seg), mix(CARD, col, .3), T, outline=col, width=2)
        self.poly(shape(emp), "", T, outline="#ffffff", width=2)
        for v, ag in zip(emp, angs):
            r_ = RR * max(.04, min(v, 1))
            self.ov(RCX + r_ * math.cos(ag), RCY + r_ * math.sin(ag), 2.6,
                    fill="#ffffff", tags=T)
        self.rr(934, 446, 12, 4, 2, fill="#ffffff", tags=T)
        self.tx(952, 448, "This employee", 9, False, MUTED, "w", T)
        self.rr(1046, 444, 12, 8, 3, fill=mix(CARD, col, .3), outline=col,
                tags=T)
        self.tx(1064, 448, "Segment average", 9, False, MUTED, "w", T)

        # interpretation (same rules as the original project)
        prof = a.loc[c]
        lines = [
            (prof['JobSatisfaction'] >= 3,
             "High job satisfaction" if prof['JobSatisfaction'] >= 3
             else "Lower job satisfaction"),
            (prof['MonthlyIncome'] >= a['MonthlyIncome'].mean(),
             "Above-average income" if prof['MonthlyIncome'] >=
                                       a['MonthlyIncome'].mean() else "Below-average income"),
            (prof['YearsAtCompany'] >= a['YearsAtCompany'].mean(),
             "Longer company experience" if prof['YearsAtCompany'] >=
                                            a['YearsAtCompany'].mean() else "Shorter company experience"),
        ]
        y = 464
        for i, (good, text) in enumerate(lines):
            x = 934 + (i % 2) * 154
            yy = y + (i // 2) * 26
            ic = GREEN if good else AMBER
            w = self.measure(text, 9.5, True) + 28
            self.rr(x, yy, w, 22, 11, fill=mix(CARD, ic, .13), tags=T)
            self.tx(x + 12, yy + 11, "✓" if good else "!", 9.5, True, ic,
                    "center", T)
            self.tx(x + 22, yy + 11, text, 9.5, True, mix(TEXT, ic, .3), "w",
                    T)
        att = self.r["attrition"]
        if att is not None:
            rate = att[c]
            ac = RED if rate > 0.2 else AMBER if rate > 0.12 else GREEN
            self.tx(1232, 501, f"{rate * 100:.0f}% left the company", 9.5,
                    True, mix(TEXT, ac, .45), "e", T)

        # highlight its persona card
        for k, bg in self.persona_bg.items():
            self.cv.itemconfig(bg, outline=CLUSTER_COLS[k] if k == c
            else BORDER, width=(2 if k == c else 1) *
                               self.S)
        if changed:
            def flash(t):
                self.cv.itemconfig(self.persona_bg[c], fill=mix(
                    mix(CARD_2, col, .25), CARD_2, t))
            self.animate("flash", 30, flash)

    # ============ interaction ============
    def set_value(self, f, v):
        if not self.ready:
            return
        self.values[f] = float(v)
        self.refresh_inputs()
        self.predict()

    def apply_preset(self, name):
        self.values.update({k: float(v) for k, v in PRESETS[name].items()})
        self.refresh_inputs()
        self.predict(animate=True)

    def reset(self):
        X = self.r["X"]
        self.values = {f: float(round(X[f].median())) for f in FEATURES}
        self.refresh_inputs()
        self.predict(animate=True)

    def set_focus(self, c):
        self.focus = None if self.focus == c else c
        for k in range(K):
            col = CLUSTER_COLS[k]
            on = self.focus is None or self.focus == k
            self.cv.itemconfig(f"cl{k}", fill=mix(CARD, col, .8 if on
            else .12))

    def bind_events(self):
        self.cv.bind("<Button-1>", self.on_press)
        self.cv.bind("<B1-Motion>", self.on_drag)
        self.cv.bind("<ButtonRelease-1>",
                     lambda e: setattr(self, "drag", None))
        self.cv.bind("<Motion>", self.on_motion)
        self.cv.bind("<Leave>", lambda e: self.cv.delete("hover"))

    def xy(self, e):
        return e.x / self.S, e.y / self.S

    def slider_at(self, x, y):
        for f, s in self.sliders.items():
            if s["x0"] - 10 <= x <= s["x1"] + 10 and abs(y - s["y"]) <= 12:
                return f
        return None

    def on_press(self, e):
        if not self.ready:
            return
        x, y = self.xy(e)
        f = self.slider_at(x, y)
        if f:
            self.drag = f
            self.on_drag(e)

    def on_drag(self, e):
        if not self.drag:
            return
        x, _ = self.xy(e)
        s = self.sliders[self.drag]
        frac = min(max((x - s["x0"]) / (s["x1"] - s["x0"]), 0), 1)
        f = self.drag
        v = self.mins[f] + frac * (self.maxs[f] - self.mins[f])
        v = round(v / 50) * 50 if f == "MonthlyIncome" else round(v)
        if v != self.values[f]:
            self.values[f] = float(v)
            self.refresh_inputs()
            self.predict()

    def on_motion(self, e):
        if not self.ready:
            return
        x, y = self.xy(e)
        self.cv.delete("hover")
        cur = self.cv.find_withtag("current")
        hand = bool(cur and "click" in self.cv.gettags(cur[0])) or \
               self.slider_at(x, y) is not None
        if GX0 - 4 <= x <= GX1 + 4 and GY0 - 4 <= y <= GY1 + 4:
            d = np.hypot(self.screen[:, 0] - x, self.screen[:, 1] - y)
            i = int(np.argmin(d))
            if d[i] < 7:
                row = self.r["df"].iloc[i]
                c = int(row["Cluster"])
                col = CLUSTER_COLS[c]
                sx, sy = self.screen[i]
                self.ov(sx, sy, 6, outline=TEXT, width=1.5, tags="hover")
                role = row["JobRole"] if "JobRole" in row else ""
                lines = [f"{role}" if role else f"Employee {i + 1}",
                         f"Age {row['Age']}  ·  {money(row['MonthlyIncome'])}"
                         f"/mo  ·  {row['YearsAtCompany']} yrs here",
                         f"{self.personas[c]['name']}" +
                         (f"  ·  {'left' if row['Attrition'] == 'Yes' else 'stayed'}"
                          if "Attrition" in row else "")]
                self.bubble(sx, sy, lines, "hover", col, GX0 - 10, GX1 + 10)
        self.cv.tag_raise("hover")
        self.cv.config(cursor="hand2" if hand else "")

    def tick(self):
        self.frame += 1
        S = self.S
        for p in self.particles:
            item, y, vy = p
            p[1] = y - vy
            dy = -vy
            if p[1] < -4:
                p[1] += H + 8
                dy += H + 8
            self.cv.move(item, 0, dy * S)
        if self.ready:
            self.cv.itemconfig("onlinedot", fill=GREEN if (self.frame // 24)
                                                          % 2 else mix(CARD, GREEN, .4))
            if self.star and self.cv.find_withtag("star"):
                ph = (self.frame % 40) / 40
                x, y = self.star
                r = 10 + 16 * ph
                self.cv.coords(self.pulse, *self.P(x - r, y - r, x + r,
                                                   y + r))
                self.cv.itemconfig(self.pulse, outline=mix(
                    CARD, TEXT, .8 * (1 - ph)))
        self.after(33, self.tick)


# ==============================================================
#   START-UP
# ==============================================================

def find_csv():
    for folder in (Path(__file__).parent, Path(os.getcwd())):
        for name in CSV_NAMES:
            path = folder / name
            if path.exists():
                return str(path)
    tmp = tk.Tk()
    tmp.withdraw()
    path = filedialog.askopenfilename(
        title="Select the IBM HR Employee Attrition CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
    tmp.destroy()
    return path or None


def main():
    try:  # crisp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    path = find_csv()
    if not path:
        sys.exit("No dataset selected.")
    TeamScope(path).mainloop()


if __name__ == "__main__":
    main()
