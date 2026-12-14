"""Convert docs/notes.html (the study-notes page) to GitHub markdown.

Writes docs/notes.md and docs/figures/notes_figN.svg. Display math becomes
```math blocks and inline math becomes $`...`$, so GitHub renders it without
markdown escaping getting in the way. SVG colours that used CSS variables are
replaced by fixed colours so the figures work as standalone images.

Usage:  python tools/notes_to_markdown.py
"""
import html
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), '..')
SRC = os.path.join(ROOT, 'docs', 'notes.html')
FIG = os.path.join(ROOT, 'docs', 'figures')
OUT = os.path.join(ROOT, 'docs', 'notes.md')
COLORS = {'var(--slate)': '#2e6f8e', 'var(--red)': '#e3120b', 'var(--mute)': '#5a6670',
          'var(--ink)': '#121212', 'var(--panel)': '#e3ecf0', 'var(--bg)': '#ffffff', 'var(--rule)': '#dde3e8', 'currentColor': '#121212'}


def math_inline(text):
    """Turn $...$ into $`...`$ and unescape entities inside math."""
    def rep(m):
        body = html.unescape(m.group(1))
        return f'$`{body}`$'
    return re.sub(r'(?<!\$)\$([^$]+?)\$(?!\$)', rep, text)


def inline(text, in_table=False):
    text = re.sub(r'\s*\n\s*', ' ', text)
    parts = re.split(r'(\$[^$]+?\$)', text)
    out = []
    for p in parts:
        if p.startswith('$') and p.endswith('$') and len(p) > 1:
            body = html.unescape(p[1:-1])
            if in_table:
                body = body.replace('\\|', '\\Vert ').replace('|', '\\vert ')
            out.append(f'$`{body}`$')
        else:
            p = re.sub(r'<strong>(.*?)</strong>', r'**\1**', p)
            p = re.sub(r'<em>(.*?)</em>', r'*\1*', p)
            p = re.sub(r'<code>(.*?)</code>', r'`\1`', p)
            p = re.sub(r'<(?!/?sub>)[^>]+>', '', p)
            out.append(html.unescape(p))
    return ''.join(out).strip()


def svg_standalone(svg):
    for k, v in COLORS.items():
        svg = svg.replace(k, v)
    vb = re.search(r'viewBox="([-\d.]+) ([-\d.]+) ([\d.]+) ([\d.]+)"', svg)
    x, y, w, h = vb.groups()
    svg = svg.replace('<svg ', f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" ', 1)
    svg = svg.replace('>', f'><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffff"/>', 1)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + svg


def convert():
    t = open(SRC, encoding='utf-8').read()
    m = t[t.index('<main>') + 6:t.index('</main>')]
    m = re.sub(r'<span class="tab">.*?</span>|<h1>.*?</h1>|<nav.*?</nav>', '', m, flags=re.S)
    os.makedirs(FIG, exist_ok=True)
    tokens = re.split(r'(<figure>.*?</figure>|<div class="box[^"]*"><div class="lbl">.*?</div>.*?</div>'
                      r'|<table.*?</table>|<ul>.*?</ul>|<ol[^>]*>.*?</ol>|<h[23][^>]*>.*?</h[23]>'
                      r'|<p[^>]*>.*?</p>|\$\$.*?\$\$)', m, flags=re.S)
    md, nfig = [], 0
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith('<figure>'):
            nfig += 1
            svg = re.search(r'<svg.*?</svg>', tok, re.S).group(0)
            name = f'notes_fig{nfig}.svg'
            with open(os.path.join(FIG, name), 'w', encoding='utf-8') as fh:
                fh.write(svg_standalone(svg))
            md.append(f'![Figure {nfig}](docs/figures/{name})')
            cap = re.search(r'<figcaption>(.*?)</figcaption>', tok, re.S)
            if cap:
                md.append(f'Figure {nfig}. {inline(cap.group(1))}')
        elif tok.startswith('<div class="box'):
            lbl = re.search(r'<div class="lbl">(.*?)</div>', tok, re.S)
            body = re.sub(r'<div class="lbl">.*?</div>', '', tok, count=1, flags=re.S)
            lines = [f'> **{inline(lbl.group(1))}**'] if lbl else []
            for chunk in re.split(r'(\$\$.*?\$\$)', body, flags=re.S):
                chunk = chunk.strip()
                if chunk.startswith('$$'):
                    lines += ['>', '> ```math'] + [f'> {x}' for x in html.unescape(chunk[2:-2]).strip().split('\n')] + ['> ```']
                else:
                    for p in re.findall(r'<p[^>]*>(.*?)</p>|<li>(.*?)</li>', chunk, re.S):
                        txt = p[0] or p[1]
                        lines += ['>', f'> {"- " if p[1] else ""}{inline(txt)}']
            md.append('\n'.join(lines))
        elif tok.startswith('<table'):
            rows = re.findall(r'<tr>(.*?)</tr>', tok, re.S)
            cells = [[inline(c, in_table=True) for c in re.findall(r'<t[dh]>(.*?)</t[dh]>', r, re.S)] for r in rows]
            n = max(len(c) for c in cells)
            if '<th>' in rows[0]:   # real header row
                head, body = cells[0], cells[1:]
            else:
                head, body = [''] * n, cells
            md.append('\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * n] + ['| ' + ' | '.join(c) + ' |' for c in body]))
        elif tok.startswith('<ul>') or tok.startswith('<ol'):
            mark = '1.' if tok.startswith('<ol') else '-'
            md.append('\n'.join(f'{mark} {inline(li)}' for li in re.findall(r'<li>(.*?)</li>', tok, re.S)))
        elif tok.startswith('<h2'):
            num = re.search(r'<span>(.*?)</span>', tok)
            title = inline(re.sub(r'<span>.*?</span>', '', tok))
            md.append(f'### {num.group(1)}. {title}' if num else f'### {title}')
        elif tok.startswith('<h3'):
            md.append(f'#### {inline(tok)}')
        elif tok.startswith('$$'):
            md.append('```math\n' + html.unescape(tok[2:-2]).strip() + '\n```')
        elif tok.startswith('<p'):
            md.append(inline(re.sub(r'^<p[^>]*>|</p>$', '', tok)))
        else:
            rest = inline(tok)
            if rest:
                md.append(rest)
    text = '\n\n'.join(md) + '\n'
    # GitHub's math renderer breaks \tag into a one-column layout: number equations by hand
    text = re.sub(r'\\operatorname\{([^}]*)\}', r'\\mathrm{\1}', text)
    text = re.sub(r'\s*\\tag\{([^}]*)\}', r' \\qquad (\1)', text)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write(text)
    return nfig


if __name__ == '__main__':
    print('figures:', convert())
