"""Minimal dependency-free SVG line plots (two panels side by side)."""
import math


def _ticks(lo, hi, log):
    if log:
        return [10**k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                if lo <= 10**k <= hi]
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / 4))
    for m in (1, 2, 5, 10):
        if span / (step * m) <= 6:
            step *= m
            break
    first = math.ceil(lo / step) * step
    out, v = [], first
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v, log):
    if log:
        return f'10<tspan baseline-shift="super" font-size="10">{int(round(math.log10(v)))}</tspan>'
    return f'{v:g}'


def panel(x, y, x0, y0, w, h, xlabel, ylabel, log=False, ylim=(0, 1.05), color='#c0392b', ref=None):
    """Return SVG elements for one panel. x must be > 0 if log."""
    pts = [(a, b) for a, b in zip(x, y) if (a > 0 or not log)]
    xs = [a for a, _ in pts]
    lo, hi = min(xs), max(xs)
    if log:
        lo, hi = 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi))
    fx = (lambda v: (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))) if log \
        else (lambda v: (v - lo) / (hi - lo))
    X = lambda v: x0 + fx(v) * w
    Y = lambda v: y0 + h - (v - ylim[0]) / (ylim[1] - ylim[0]) * h
    e = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#333" stroke-width="1"/>']
    for t in _ticks(lo, hi, log):
        e.append(f'<line x1="{X(t):.1f}" y1="{y0+h}" x2="{X(t):.1f}" y2="{y0+h+5}" stroke="#333"/>')
        e.append(f'<line x1="{X(t):.1f}" y1="{y0}" x2="{X(t):.1f}" y2="{y0+h}" stroke="#ddd" stroke-width=".6"/>')
        e.append(f'<text x="{X(t):.1f}" y="{y0+h+20}" text-anchor="middle" font-size="12">{_fmt(t, log)}</text>')
    for t in _ticks(ylim[0], 1.0, False):
        e.append(f'<line x1="{x0-5}" y1="{Y(t):.1f}" x2="{x0}" y2="{Y(t):.1f}" stroke="#333"/>')
        e.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0+w}" y2="{Y(t):.1f}" stroke="#ddd" stroke-width=".6"/>')
        e.append(f'<text x="{x0-9}" y="{Y(t)+4:.1f}" text-anchor="end" font-size="12">{t:g}</text>')
    if ref is not None:
        e.append(f'<line x1="{x0}" y1="{Y(ref):.1f}" x2="{x0+w}" y2="{Y(ref):.1f}" stroke="#555" stroke-dasharray="4 4"/>')
    poly = ' '.join(f'{X(a):.2f},{Y(b):.2f}' for a, b in pts)
    e.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2"/>')
    for a, b in pts[:: max(1, len(pts) // 40)]:
        e.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="2.6" fill="{color}"/>')
    e.append(f'<text x="{x0+w/2}" y="{y0+h+40}" text-anchor="middle" font-size="13">{xlabel}</text>')
    e.append(f'<text transform="translate({x0-42},{y0+h/2}) rotate(-90)" text-anchor="middle" font-size="13">{ylabel}</text>')
    return e


def two_panel(path, title, left, right):
    """left/right: dicts of panel() keyword arguments (x, y, xlabel, ...)."""
    e = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 330" width="820" height="330" '
         'font-family="Helvetica, Arial, sans-serif" fill="#222">',
         '<rect width="820" height="330" fill="#fff"/>',
         f'<text x="410" y="24" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>']
    e += panel(x0=75, y0=45, w=310, h=220, **left)
    e += panel(x0=490, y0=45, w=310, h=220, **right)
    e.append('</svg>')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(e))


def panel_multi(series, x0, y0, w, h, xlabel, ylabel, log=False, ylim=(0, 1.05), ref=None):
    """Several curves on one panel. series: list of dicts x, y, color, label, dash."""
    xs = [a for s in series for a in s['x'] if (a > 0 or not log)]
    lo, hi = min(xs), max(xs)
    if log:
        lo, hi = 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi))
    fx = (lambda v: (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))) if log \
        else (lambda v: (v - lo) / (hi - lo))
    X = lambda v: x0 + fx(v) * w
    Y = lambda v: y0 + h - (v - ylim[0]) / (ylim[1] - ylim[0]) * h
    e = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#333" stroke-width="1"/>']
    for t in _ticks(lo, hi, log):
        e.append(f'<line x1="{X(t):.1f}" y1="{y0+h}" x2="{X(t):.1f}" y2="{y0+h+5}" stroke="#333"/>')
        e.append(f'<line x1="{X(t):.1f}" y1="{y0}" x2="{X(t):.1f}" y2="{y0+h}" stroke="#ddd" stroke-width=".6"/>')
        e.append(f'<text x="{X(t):.1f}" y="{y0+h+20}" text-anchor="middle" font-size="12">{_fmt(t, log)}</text>')
    for t in _ticks(ylim[0], 1.0, False):
        e.append(f'<line x1="{x0-5}" y1="{Y(t):.1f}" x2="{x0}" y2="{Y(t):.1f}" stroke="#333"/>')
        e.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0+w}" y2="{Y(t):.1f}" stroke="#ddd" stroke-width=".6"/>')
        e.append(f'<text x="{x0-9}" y="{Y(t)+4:.1f}" text-anchor="end" font-size="12">{t:g}</text>')
    if ref is not None:
        e.append(f'<line x1="{x0}" y1="{Y(ref):.1f}" x2="{x0+w}" y2="{Y(ref):.1f}" stroke="#555" stroke-dasharray="4 4"/>')
    for s in series:
        pts = [(a, b) for a, b in zip(s['x'], s['y']) if (a > 0 or not log)]
        poly = ' '.join(f'{X(a):.2f},{Y(b):.2f}' for a, b in pts)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get('dash') else ''
        e.append(f'<polyline points="{poly}" fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}"{dash}/>')
    e.append(f'<text x="{x0+w/2}" y="{y0+h+40}" text-anchor="middle" font-size="13">{xlabel}</text>')
    e.append(f'<text transform="translate({x0-42},{y0+h/2}) rotate(-90)" text-anchor="middle" font-size="13">{ylabel}</text>')
    return e


def two_panel_multi(path, title, series, left, right):
    """Two panels (Lindblad time, Hamiltonian time) with a shared legend below."""
    H = 360
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {H}" width="820" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif" fill="#222">',
         f'<rect width="820" height="{H}" fill="#fff"/>',
         f'<text x="410" y="24" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>']
    e += panel_multi([dict(s, x=s['t']) for s in series], x0=75, y0=45, w=310, h=220, **left)
    e += panel_multi([dict(s, x=s['tH']) for s in series], x0=490, y0=45, w=310, h=220, **right)
    lx = 410 - 95 * len(series) + 10
    for i, s in enumerate(series):
        x = lx + 190 * i
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get('dash') else ''
        e.append(f'<line x1="{x}" y1="{H-18}" x2="{x+28}" y2="{H-18}" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}"{dash}/>')
        e.append(f'<text x="{x+34}" y="{H-14}" font-size="12">{s["label"]}</text>')
    e.append('</svg>')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(e))
