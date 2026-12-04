"""Ядро анализа видео с дрона: вода, ширина, скорость, расход, телеметрия."""
import csv
import math
import os
import re
import bisect
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# ключ: (подпись RU, подпись EN для видео, цвет BGR, цвет HEX)
STATUS = {
    "drought": ("ЗАСУХА", "DROUGHT", (0, 140, 255), "#ff9800"),
    "normal":  ("НОРМА", "NORMAL", (0, 200, 0), "#2ecc71"),
    "warning": ("ВНИМАНИЕ", "WARNING", (0, 255, 255), "#f1c40f"),
    "flood":   ("ПАВОДОК", "FLOOD", (0, 0, 255), "#e74c3c"),
}

# Запасной трек (вдоль Сырдарьи у Кызылорды), если OSM недоступен
DEMO_TRACK = [(44.80, 65.45), (44.84, 65.50), (44.88, 65.56), (44.92, 65.62)]


def classify(ratio: float) -> str:
    """ratio = текущая ширина реки / нормальная ширина."""
    if ratio < 0.6:
        return "drought"
    if ratio < 1.25:
        return "normal"
    if ratio < 1.5:
        return "warning"
    return "flood"


@dataclass
class Config:
    altitude: float = 100.0            # высота полёта, м
    hfov: float = 70.0                 # горизонтальный угол обзора, град
    depth: float = 2.0                 # средняя глубина, м (ПРЕДПОЛОЖЕНИЕ)
    normal_width: Optional[float] = None  # м; None/0 = авто по первым секундам
    warmup_s: float = 5.0


def default_range():
    return np.array([80, 30, 30], np.uint8), np.array([130, 255, 255], np.uint8)


def segment_water(frame, lo, hi):
    """Маска воды. TODO: заменить на нейросеть (U-Net/SegFormer) для реальной эксплуатации."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8) * 255


def river_width_px(mask) -> float:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    length = max(w, h)
    return cv2.contourArea(c) / length if length > 0 else 0.0


def surface_velocity(prev_gray, gray, mask, gsd, fps) -> float:
    """Скорость поверхности (м/с) по оптическому потоку; движение дрона вычитается по берегу."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 21, 3, 5, 1.1, 0)
    water, bank = mask > 0, mask == 0
    if water.sum() < 200 or bank.sum() < 200:
        return 0.0
    v_px = np.linalg.norm(flow[water].mean(0) - np.median(flow[bank], axis=0))
    return float(v_px * gsd * fps)


class Analyzer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lo, self.hi = default_range()
        self.reset()

    def reset(self):
        self.prev_gray = None
        self.hist = []
        self.auto_normal = None
        self.v_ema = 0.0

    @property
    def normal_width(self):
        return self.cfg.normal_width or self.auto_normal

    def calibrate(self, frame, nx, ny, r=14):
        """Калибровка цвета воды по клику (nx, ny - доли от размера кадра)."""
        H, W = frame.shape[:2]
        cx, cy = int(nx * W), int(ny * H)
        patch = frame[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]
        if patch.size == 0:
            return
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        mean = hsv.mean(0)
        std = np.maximum(hsv.std(0), [4, 18, 18])
        self.lo = np.clip(mean - 3 * std, 0, 255).astype(np.uint8)
        self.hi = np.clip(mean + 3 * std, 0, 255).astype(np.uint8)

    def process(self, frame, fps, alt=None, t=0.0, update=True):
        cfg = self.cfg
        alt = alt or cfg.altitude
        H, W = frame.shape[:2]
        gsd = 2 * alt * math.tan(math.radians(cfg.hfov / 2)) / W  # м/пиксель
        mask = segment_water(frame, self.lo, self.hi)
        width_m = river_width_px(mask) * gsd
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        v = self.v_ema
        if update:
            if self.prev_gray is not None:
                raw = surface_velocity(self.prev_gray, gray, mask, gsd, fps)
                self.v_ema = 0.8 * self.v_ema + 0.2 * raw
                v = self.v_ema
            self.prev_gray = gray
            if not cfg.normal_width and self.auto_normal is None:
                self.hist.append(width_m)
                if t >= cfg.warmup_s and self.hist:
                    self.auto_normal = float(np.median(self.hist))

        normal = self.normal_width
        ratio = width_m / normal if normal else 1.0
        status = classify(ratio)
        q = 0.85 * v * width_m * cfg.depth * 0.7  # Q = k_v * v * (B * h * k_a)

        # рисуем
        out = frame.copy()
        color = STATUS[status][2]
        overlay = out.copy()
        overlay[mask > 0] = color
        out = cv2.addWeighted(overlay, 0.4, out, 0.6, 0)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
        label = STATUS[status][1] if normal else "CALIBRATING..."
        cv2.rectangle(out, (0, 0), (W, 26), (0, 0, 0), -1)
        cv2.putText(out, f"{label}  W={width_m:.0f}m  v={v:.2f}m/s  Q={q:.0f}m3/s",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return dict(frame=out, width_m=width_m, v=v, q=q, status=status, ratio=ratio)


def _hav(a, b):
    """Расстояние между (lat, lon) в метрах."""
    R = 6371000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def chain_ways(ways):
    """Склеивает кусочки русла (OSM-ways) в один непрерывный маршрут по течению
    (к Аральскому морю, т.е. на запад)."""
    key = lambda p: (round(p[0], 5), round(p[1], 5))
    ways = [[tuple(p) for p in w] for w in ways if len(w) > 1]
    if not ways:
        return []
    length = lambda w: sum(_hav(a, b) for a, b in zip(w, w[1:]))
    ways.sort(key=length, reverse=True)
    chain, used = list(ways[0]), {0}
    changed = True
    while changed:
        changed = False
        for end in ("tail", "head"):
            tip = key(chain[-1]) if end == "tail" else key(chain[0])
            best = None
            for i, w in enumerate(ways):
                if i in used:
                    continue
                if key(w[0]) == tip:
                    cand = w
                elif key(w[-1]) == tip:
                    cand = w[::-1]
                else:
                    continue
                L = length(cand)
                if best is None or L > best[1]:
                    best = (i, L, cand)
            if best:
                used.add(best[0])
                c = best[2]
                chain = chain + c[1:] if end == "tail" else c[::-1][:-1] + chain
                changed = True
    if chain[0][1] < chain[-1][1]:
        chain.reverse()
    return chain


# ---------------- телеметрия ----------------
class Telemetry:
    """GPS дрона: CSV (t,lat,lon[,alt]) или DJI .SRT. Без файла дрон летит по руслу реки."""

    def __init__(self):
        self.points = []            # (t, lat, lon, alt|None)
        self.source = "демо (по руслу реки)"
        self.demo_speed = 10.0      # м/с - скорость дрона в демо-режиме
        self._s0 = 0.0
        self.set_fallback(DEMO_TRACK)

    def set_fallback(self, track, start=None):
        """track - маршрут вдоль реки; start - (lat, lon) где начинать полёт."""
        self.fallback = [tuple(p) for p in track]
        self._cum = [0.0]
        for a, b in zip(self.fallback, self.fallback[1:]):
            self._cum.append(self._cum[-1] + _hav(a, b))
        self._s0 = 0.0
        if start and len(self.fallback) > 1:
            d = [_hav(start, p) for p in self.fallback]
            i = min(range(len(d)), key=d.__getitem__)
            if d[i] < 30000:  # ближе 30 км - стартуем рядом с этой точкой
                self._s0 = self._cum[i]

    def load(self, path):
        pts = self._load_srt(path) if path.lower().endswith(".srt") else self._load_csv(path)
        if not pts:
            raise ValueError("В файле нет координат")
        self.points = sorted(pts, key=lambda p: p[0])
        self.source = os.path.basename(path)

    @staticmethod
    def _load_csv(path):
        pts = []
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r = {k.strip().lower(): v for k, v in r.items()}
                alt = float(r["alt"]) if r.get("alt") else None
                pts.append((float(r["t"]), float(r["lat"]), float(r["lon"]), alt))
        return pts

    @staticmethod
    def _load_srt(path):
        text = open(path, encoding="utf-8", errors="ignore").read()
        pts = []
        for b in re.split(r"\n\s*\n", text):
            tm = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", b)
            la = re.search(r"\blat(?:itude)?\s*:\s*(-?\d+\.\d+)", b, re.I)
            lo = re.search(r"\blon(?:gitude)?\s*:\s*(-?\d+\.\d+)", b, re.I)
            if not (tm and la and lo):
                continue
            h, m, s, ms = tm.groups()
            t = int(h) * 3600 + int(m) * 60 + int(s) + float("0." + ms)
            al = re.search(r"rel_alt\s*:\s*(-?\d+\.?\d*)", b)
            pts.append((t, float(la.group(1)), float(lo.group(1)),
                        float(al.group(1)) if al else None))
        return pts

    def position(self, t, duration):
        """-> (lat, lon, alt|None)"""
        P = self.points
        if P:
            if t <= P[0][0]:
                return P[0][1], P[0][2], P[0][3]
            for a, b in zip(P, P[1:]):
                if a[0] <= t <= b[0]:
                    k = (t - a[0]) / max(b[0] - a[0], 1e-6)
                    return (a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2]), a[3])
            return P[-1][1], P[-1][2], P[-1][3]
        tr, cum = self.fallback, self._cum
        if len(tr) == 1 or cum[-1] == 0:
            return tr[0][0], tr[0][1], None
        need = self.demo_speed * duration
        s0 = min(self._s0, max(cum[-1] - need, 0.0))   # чтобы маршрут не вылез за конец реки
        target = min(s0 + self.demo_speed * t, cum[-1])
        i = max(bisect.bisect_left(cum, target), 1)
        i = min(i, len(cum) - 1)
        k = (target - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-9)
        a, b = tr[i - 1], tr[i]
        return a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]), None
