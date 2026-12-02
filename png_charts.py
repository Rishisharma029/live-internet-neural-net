"""Pure-Python stdlib PNG chart and architecture diagram renderer for WebNet v2 emails.

Generates crisp dark-theme RGB PNG images using only `zlib`, `struct`, and `math`
so charts render reliably both on Windows and on GitHub Actions Ubuntu runners
without external plotting dependencies.
"""

from __future__ import annotations

import math
import struct
import zlib

# Crisp 5x7 pixel font for uppercase letters, digits, and telemetry punctuation.
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "%": ("11001", "11010", "00100", "00100", "01011", "10011", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
}


class Canvas:
    """Lightweight RGB pixel canvas with primitives and PNG encoder."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (11, 17, 32)) -> None:
        self.w = width
        self.h = height
        self.buf = bytearray(bg) * (width * height)

    def _blend_px(self, x: int, y: int, color: tuple[int, int, int], alpha: float = 1.0) -> None:
        if x < 0 or y < 0 or x >= self.w or y >= self.h:
            return
        idx = (y * self.w + x) * 3
        if alpha >= 0.999:
            self.buf[idx] = color[0]
            self.buf[idx + 1] = color[1]
            self.buf[idx + 2] = color[2]
        elif alpha > 0.0:
            inv = 1.0 - alpha
            self.buf[idx] = int(self.buf[idx] * inv + color[0] * alpha)
            self.buf[idx + 1] = int(self.buf[idx + 1] * inv + color[1] * alpha)
            self.buf[idx + 2] = int(self.buf[idx + 2] * inv + color[2] * alpha)

    def fill_rect(
        self, x: int, y: int, w: int, h: int, color: tuple[int, int, int], alpha: float = 1.0
    ) -> None:
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(self.w, int(x + w))
        y1 = min(self.h, int(y + h))
        if alpha >= 0.999:
            row_bytes = bytes(color) * max(0, x1 - x0)
            for yy in range(y0, y1):
                start = (yy * self.w + x0) * 3
                self.buf[start : start + len(row_bytes)] = row_bytes
        else:
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    self._blend_px(xx, yy, color, alpha)

    def stroke_rect(self, x: int, y: int, w: int, h: int, color: tuple[int, int, int], thickness: int = 1) -> None:
        self.fill_rect(x, y, w, thickness, color)
        self.fill_rect(x, y + h - thickness, w, thickness, color)
        self.fill_rect(x, y, thickness, h, color)
        self.fill_rect(x + w - thickness, y, thickness, h, color)

    def draw_circle(self, cx: float, cy: float, r: float, color: tuple[int, int, int]) -> None:
        r2 = r * r
        for yy in range(int(cy - r - 1), int(cy + r + 2)):
            for xx in range(int(cx - r - 1), int(cx + r + 2)):
                dx = xx - cx
                dy = yy - cy
                d2 = dx * dx + dy * dy
                if d2 <= r2:
                    self._blend_px(xx, yy, color, 1.0)
                elif d2 <= (r + 1.0) ** 2:
                    dist = math.sqrt(d2)
                    self._blend_px(xx, yy, color, max(0.0, 1.0 - (dist - r)))

    def draw_line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: tuple[int, int, int],
        thickness: float = 1.5,
        alpha: float = 1.0,
    ) -> None:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist * 1.5)))
        r = max(0.5, thickness / 2.0)
        for i in range(steps + 1):
            t = i / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            for oy in range(int(math.floor(-r - 1)), int(math.ceil(r + 2))):
                for ox in range(int(math.floor(-r - 1)), int(math.ceil(r + 2))):
                    d = math.hypot(ox, oy)
                    if d <= r:
                        self._blend_px(int(round(px)) + ox, int(round(py)) + oy, color, alpha)
                    elif d <= r + 0.8:
                        self._blend_px(
                            int(round(px)) + ox,
                            int(round(py)) + oy,
                            color,
                            alpha * max(0.0, 1.0 - (d - r) / 0.8),
                        )

    def draw_dashed_h(self, x0: int, x1: int, y: int, color: tuple[int, int, int], dash: int = 6) -> None:
        x = x0
        while x < x1:
            self.fill_rect(x, y, min(dash, x1 - x), 1, color)
            x += dash * 2

    def draw_text(
        self, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 2
    ) -> None:
        up = str(text).upper()
        cx = int(x)
        step_x = 6 * scale
        for ch in up:
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for row_i, row_bits in enumerate(glyph):
                for col_i, bit in enumerate(row_bits):
                    if bit == "1":
                        self.fill_rect(cx + col_i * scale, y + row_i * scale, scale, scale, color)
            cx += step_x

    def text_width(self, text: str, scale: int = 2) -> int:
        if not text:
            return 0
        return len(text) * 6 * scale - scale

    def to_png(self) -> bytes:
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # PNG filter type 0 (None)
            row_start = y * stride
            raw.extend(self.buf[row_start : row_start + stride])
        comp = zlib.compress(bytes(raw), level=6)

        def chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def render_loss_chart_png(snapshot: dict, width: int = 760, height: int = 270) -> bytes:
    """Render live training loss, EMA loss, and validation trajectory PNG chart."""
    c = Canvas(width, height, bg=(11, 17, 32))
    c.stroke_rect(0, 0, width, height, (30, 41, 59), thickness=2)

    st = snapshot.get("state") or {}
    bm = (snapshot.get("benchmark") or {}).get("latest") or {}
    hist = list(st.get("loss_history") or [])
    if len(hist) < 2:
        # Synthesize minimal two-point visual from initial & current loss if cold-started
        s0 = max(0, int(st.get("step") or 1) - 10)
        s1 = int(st.get("step") or 1)
        hist = [
            {"step": s0, "loss": float(st.get("initial_loss") or 4.585), "ema_loss": float(st.get("ema_loss") or 4.585),
             "val_loss": float(st.get("val_loss") or 4.585)},
            {"step": s1, "loss": float(st.get("ema_loss") or 2.0), "ema_loss": float(st.get("ema_loss") or 2.0),
             "val_loss": float(st.get("val_loss") or 2.0)},
        ]

    # Header bar
    c.fill_rect(2, 2, width - 4, 42, (15, 23, 42))
    c.draw_text(18, 16, "TRAINING LOSS & GENERALIZATION TRAJECTORY", (241, 245, 249), scale=2)
    step_badge = f"STEP {int(st.get('step') or 0):,}"
    c.draw_text(width - c.text_width(step_badge, 2) - 18, 16, step_badge, (56, 189, 248), scale=2)

    pad_l, pad_r, pad_t, pad_b = 64, 24, 62, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    c.fill_rect(pad_l, pad_t, plot_w, plot_h, (15, 23, 42))
    c.stroke_rect(pad_l, pad_t, plot_w, plot_h, (51, 65, 85), thickness=1)

    raw_vals = [float(p.get("loss") or 0.0) for p in hist]
    ema_vals = [float(p.get("ema_loss") or p.get("loss") or 0.0) for p in hist]
    val_vals = [float(p.get("val_loss") or ema_vals[i]) for i, p in enumerate(hist)]
    all_vals = [v for v in raw_vals + ema_vals + val_vals if v > 0]
    y_min = max(0.0, min(all_vals) * 0.90) if all_vals else 0.0
    y_max = max(0.8, min(5.2, max(all_vals) * 1.06)) if all_vals else 4.6
    if y_max - y_min < 0.35:
        y_max = y_min + 0.35

    def to_xy(idx: int, val: float) -> tuple[float, float]:
        x = pad_l + (idx / max(1, len(hist) - 1)) * plot_w
        norm = (val - y_min) / (y_max - y_min)
        y = pad_t + plot_h - max(0.0, min(1.0, norm)) * plot_h
        return x, y

    # Y gridlines + labels
    for tick_i in range(5):
        frac = tick_i / 4.0
        yv = y_min + (y_max - y_min) * frac
        yy = int(pad_t + plot_h - frac * plot_h)
        c.draw_dashed_h(pad_l + 1, pad_l + plot_w - 1, yy, (30, 41, 59), dash=5)
        lbl = f"{yv:.2f}"
        c.draw_text(pad_l - c.text_width(lbl, 1) - 8, yy - 3, lbl, (148, 163, 184), scale=1)

    # Random baseline marker if visible
    if y_min <= 4.585 <= y_max:
        _, by = to_xy(0, 4.585)
        c.draw_dashed_h(pad_l + 1, pad_l + plot_w - 1, int(by), (239, 68, 68), dash=4)
        c.draw_text(pad_l + 6, int(by) - 9, "RANDOM 4.585", (248, 113, 113), scale=1)

    # Shaded area under EMA curve
    for idx in range(len(hist)):
        ex, ey = to_xy(idx, ema_vals[idx])
        c.fill_rect(int(ex), int(ey), max(2, plot_w // len(hist) + 1), int(pad_t + plot_h - ey), (56, 189, 248), 0.08)

    # Plot Raw Loss, Val Loss, EMA Loss
    for i in range(len(hist) - 1):
        c.draw_line(*to_xy(i, raw_vals[i]), *to_xy(i + 1, raw_vals[i + 1]), (100, 116, 139), 1.2, 0.75)
    for i in range(len(hist) - 1):
        c.draw_line(*to_xy(i, val_vals[i]), *to_xy(i + 1, val_vals[i + 1]), (251, 191, 36), 2.0, 0.95)
    for i in range(len(hist) - 1):
        c.draw_line(*to_xy(i, ema_vals[i]), *to_xy(i + 1, ema_vals[i + 1]), (56, 189, 248), 2.5, 1.0)

    ex_last, ey_last = to_xy(len(hist) - 1, ema_vals[-1])
    c.draw_circle(ex_last, ey_last, 4.0, (56, 189, 248))
    vx_last, vy_last = to_xy(len(hist) - 1, val_vals[-1])
    c.draw_circle(vx_last, vy_last, 3.5, (251, 191, 36))

    # Legend + X axis step range
    s_start = int(hist[0].get("step") or 0)
    s_end = int(hist[-1].get("step") or 0)
    c.draw_text(pad_l, height - 26, f"STEP {s_start:,}", (148, 163, 184), scale=1)
    mid_x = pad_l + plot_w // 2 - 40
    c.draw_text(mid_x, height - 26, f"BENCH LOSS: {float(bm.get('bench_loss') or 0.0):.3f}", (52, 211, 153), scale=1)
    end_lbl = f"STEP {s_end:,}"
    c.draw_text(pad_l + plot_w - c.text_width(end_lbl, 1), height - 26, end_lbl, (148, 163, 184), scale=1)

    # Top-right legend inside plot
    lx = pad_l + plot_w - 220
    ly = pad_t + 10
    c.fill_rect(lx - 8, ly - 5, 222, 42, (11, 17, 32), 0.85)
    c.fill_rect(lx, ly + 2, 14, 3, (56, 189, 248))
    c.draw_text(lx + 20, ly, f"EMA LOSS  {ema_vals[-1]:.3f}", (226, 232, 240), scale=1)
    c.fill_rect(lx, ly + 14, 14, 3, (251, 191, 36))
    c.draw_text(lx + 20, ly + 12, f"VAL LOSS  {val_vals[-1]:.3f}", (226, 232, 240), scale=1)
    c.fill_rect(lx, ly + 26, 14, 2, (100, 116, 139))
    c.draw_text(lx + 20, ly + 24, "RAW BATCH LOSS", (148, 163, 184), scale=1)

    return c.to_png()


def render_domain_bars_png(snapshot: dict, width: int = 760, height: int = 240) -> bytes:
    """Render 100%-scale per-domain accuracy and entropy-reduction bars as PNG."""
    c = Canvas(width, height, bg=(11, 17, 32))
    c.stroke_rect(0, 0, width, height, (30, 41, 59), thickness=2)

    st = snapshot.get("state") or {}
    bm = (snapshot.get("benchmark") or st.get("fixed_benchmark") or {}).get("latest") or {}
    domains = list(bm.get("domains") or [])
    init_loss = float(st.get("initial_loss") or 4.585)
    if init_loss <= 0:
        init_loss = 4.585

    c.fill_rect(2, 2, width - 4, 40, (15, 23, 42))
    c.draw_text(18, 15, "DOMAIN MASTERY & BENCHMARK BREAKDOWN (0-100%)", (241, 245, 249), scale=2)

    # Legend
    c.fill_rect(width - 280, 50, 12, 10, (16, 185, 129))
    c.draw_text(width - 262, 52, "ACC %", (203, 213, 225), scale=1)
    c.fill_rect(width - 180, 50, 12, 10, (168, 85, 247))
    c.draw_text(width - 162, 52, "LOSS CUT %", (203, 213, 225), scale=1)

    if not domains:
        c.draw_text(24, 110, "BENCHMARK DOMAIN STATS PENDING FIRST EVALUATION", (148, 163, 184), scale=2)
        return c.to_png()

    bar_x = 175
    bar_max_w = 435
    row_y = 72
    for pct_tick in (0, 25, 50, 75, 100):
        tx = bar_x + int(bar_max_w * pct_tick / 100.0)
        for yy in range(row_y - 4, row_y + 158, 6):
            c.fill_rect(tx, yy, 1, 3, (30, 41, 59))
        tlbl = f"{pct_tick}%"
        c.draw_text(tx - c.text_width(tlbl, 1) // 2, row_y + 160, tlbl, (148, 163, 184), scale=1)

    for dom in domains[:4]:
        name = str(dom.get("domain") or "Domain")[:14]
        acc = max(0.0, min(100.0, float(dom.get("acc") or 0.0)))
        loss_val = float(dom.get("loss") or init_loss)
        loss_cut = max(0.0, min(100.0, ((init_loss - loss_val) / init_loss) * 100.0))

        c.draw_text(20, row_y + 8, name, (226, 232, 240), scale=2)

        # Accuracy bar
        c.fill_rect(bar_x, row_y + 2, bar_max_w, 12, (30, 41, 59))
        c.fill_rect(bar_x, row_y + 2, max(2, int(bar_max_w * acc / 100.0)), 12, (16, 185, 129))
        c.draw_text(bar_x + bar_max_w + 12, row_y + 4, f"ACC {acc:.1f}%", (52, 211, 153), scale=1)

        # Loss reduction bar
        c.fill_rect(bar_x, row_y + 18, bar_max_w, 12, (30, 41, 59))
        c.fill_rect(bar_x, row_y + 18, max(2, int(bar_max_w * loss_cut / 100.0)), 12, (168, 85, 247))
        c.draw_text(bar_x + bar_max_w + 12, row_y + 20, f"CUT {loss_cut:.1f}% (L={loss_val:.2f})",
                    (216, 180, 254), scale=1)

        row_y += 40

    return c.to_png()


def render_pipeline_diagram_png(
    snapshot: dict,
    pcts: dict[str, object],
    width: int = 760,
    height: int = 235,
    is_offline: bool = False,
    age_min: float | None = None,
) -> bytes:
    """Render full-system live architecture flowchart as a high-contrast dark PNG."""
    c = Canvas(width, height, bg=(11, 17, 32))
    c.stroke_rect(0, 0, width, height, (30, 41, 59), thickness=2)

    st = snapshot.get("state") or {}
    ar = snapshot.get("archive") or {}
    bm = (snapshot.get("benchmark") or st.get("fixed_benchmark") or {}).get("latest") or {}
    crawler = st.get("crawler") or {}
    rb = (snapshot.get("robots") or {}).get("stats") or (crawler.get("robots_stats") or {}).get("stats") or {}

    c.fill_rect(2, 2, width - 4, 40, (15, 23, 42))
    c.draw_text(18, 15, "WEBNET V2 ARCHITECTURE & CLOUD FAILOVER", (241, 245, 249), scale=2)
    status_txt = "STATUS: OFFLINE" if is_offline else "STATUS: LIVE"
    status_col = (248, 113, 113) if is_offline else (52, 211, 153)
    c.draw_text(width - c.text_width(status_txt, 2) - 18, 15, status_txt, status_col, scale=2)

    def draw_node(x: int, y: int, w: int, h: int, accent: tuple[int, int, int], t1: str, t2: str, t3: str) -> None:
        c.fill_rect(x, y, w, h, (15, 23, 42))
        c.stroke_rect(x, y, w, h, accent, thickness=2)
        c.fill_rect(x, y, w, 20, accent)
        c.draw_text(x + 8, y + 6, t1, (11, 17, 32), scale=1)
        c.draw_text(x + 8, y + 29, t2, (241, 245, 249), scale=1)
        c.draw_text(x + 8, y + 44, t3, (148, 163, 184), scale=1)

    def draw_arrow_r(x0: int, y: int, x1: int, col: tuple[int, int, int] = (100, 116, 139)) -> None:
        c.draw_line(x0, y, x1, y, col, 2.0)
        c.draw_line(x1 - 5, y - 4, x1, y, col, 2.0)
        c.draw_line(x1 - 5, y + 4, x1, y, col, 2.0)

    seed_n = int(st.get("seed_pool_count") or 200)
    # Top Row: Live Pipeline (4 boxes)
    y_top, nw, nh = 56, 162, 66
    draw_node(18, y_top, nw, nh, (56, 189, 248), "1. LIVE INGEST",
              f"8 APIS + {seed_n} SEEDS", f"QUEUE: {int(rb.get('frontier_size') or 0)}")
    draw_arrow_r(182, y_top + nh // 2, 204)
    draw_node(206, y_top, nw, nh, (52, 211, 153), "2. ROBOTS + SSRF",
              f"ALLOW: {int(rb.get('robots_allowed') or 0)}", f"SQLITE: {int(ar.get('total_docs') or 0)} DOCS")
    draw_arrow_r(370, y_top + nh // 2, 392)
    draw_node(394, y_top, nw, nh, (192, 132, 252), "3. INTERNETNETV2",
              f"STEP {int(st.get('step') or 0):,}", f"LOSS CUT: {pcts.get('loss_reduction_pct')}%")
    draw_arrow_r(558, y_top + nh // 2, 580)
    draw_node(582, y_top, nw, nh, (251, 191, 36), "4. 16-DOC BENCH",
              f"ACC: {float(bm.get('bench_acc') or 0.0):.1f}%", f"BPB: {float(bm.get('bench_bpb') or 0.0):.3f}")

    # Connector down from Box 3 to Failover Layer
    c.draw_line(475, y_top + nh, 475, 136, (100, 116, 139), 2.0)
    c.draw_line(129, 136, 629, 136, (100, 116, 139), 2.0)
    for tx in (129, 379, 629):
        c.draw_line(tx, 136, tx, 150, (100, 116, 139), 2.0)
        c.draw_line(tx - 4, 146, tx, 150, (100, 116, 139), 2.0)
        c.draw_line(tx + 4, 146, tx, 150, (100, 116, 139), 2.0)

    # Bottom Row: Always-On Failover Telemetry (3 wider boxes)
    y_bot, bw, bh = 152, 222, 66
    if is_offline:
        age_lbl = f"LAST SEEN: {int(round(age_min))}M AGO" if age_min is not None else "NO RECENT PING"
        draw_node(18, y_bot, bw, bh, (100, 116, 139), "LAPTOP SHUT DOWN",
                  age_lbl, f"LAST TOKEN GOAL: {pcts.get('token_milestone_pct')}%")
    else:
        draw_node(18, y_bot, bw, bh, (56, 189, 248), "LAPTOP AWAKE (WIN)",
                  "5M HEARTBEAT + 30M SMTP", f"TOKEN GOAL: {pcts.get('token_milestone_pct')}%")
    draw_arrow_r(242, y_bot + bh // 2, 266, (56, 189, 248))
    draw_node(268, y_bot, bw, bh, (148, 163, 184), "SECRET GITHUB GIST",
              "REAL-TIME TELEMETRY SYNC", "SHARED STATE + CHARTS")
    draw_arrow_r(492, y_bot + bh // 2, 516, (248, 113, 113))
    cloud_title = "ACTIVE CLOUD SENDER" if is_offline else "LAPTOP CLOSED (CLOUD)"
    draw_node(518, y_bot, bw, bh, (248, 113, 113), cloud_title,
              "GITHUB ACTIONS FAILOVER", "SENDS CHARTS + LAST STEP")

    return c.to_png()
