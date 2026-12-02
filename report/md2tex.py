import re
src = open('report.md', encoding='utf-8').read()
KEYS = {1:'kalman1960',2:'butterworth1930',3:'donoho1994',4:'breiman2001',5:'hochreiter1997',6:'krishnan2015',7:'revach2022',
        8:'xie2019',9:'anguita2013',10:'ronao2016',11:'xia2020',12:'ordonez2016',13:'denoisinghurts2025',14:'saved2025',
        15:'ctdenoise2021',16:'paszke2019',17:'pedregosa2011',18:'lee2019',19:'kingma2015'}

MATH = {}
def M(latex):
    k = f'@@M{len(MATH)}@@'; MATH[k] = latex; return k

# ---- pre-substitutions of math-like strings (longest first) ----
subs = [
 ("P⁻ = P + Q, K = P⁻ / (P⁻ + R), x_t = x_{t-1} + K (z_t − x_{t-1}), P = (1 − K) P⁻.",
  r"\begin{equation}P^- = P+Q,\quad K=\frac{P^-}{P^-+R},\quad x_t = x_{t-1}+K\,(z_t-x_{t-1}),\quad P=(1-K)\,P^-.\end{equation}"),
 ("R = α · r² / r̄²", r"$R=\alpha\, r^2/\bar r^2$"),
 ("(α σ̂)²", r"$(\alpha\hat\sigma)^2$"),
 ("r̄²", r"$\bar r^2$"), ("r²", r"$r^2$"), ("σ̂", r"$\hat\sigma$"),
 ("10⁻³", r"$10^{-3}$"), ("0.6745√2", r"$0.6745\sqrt{2}$"),
 ("state x_t,", "state "+M(r"$x_t$")+","),
 ("x_{t-1}", r"$x_{t-1}$"),
]
for a, b in subs:
    src = src.replace(a, M(b))

CHARS = {'−': '$-$', '×': r'$\times$', '–': '--', 'α': r'$\alpha$', '∈': r'$\in$', '·': r'$\cdot$', '~': r'$\sim$'}

def esc(t):
    urls, cites = [], []
    def u(m):
        urls.append(m.group(0)); return f'@@U{len(urls)-1}@@'
    t = re.sub(r'https?://[^\s)]+', u, t)
    def cite(m):
        nums = [int(x) for x in re.split(r'\s*,\s*', m.group(1))]
        cites.append('~\\cite{' + ','.join(KEYS[n] for n in nums) + '}')
        return f'@@C{len(cites)-1}@@'
    t = re.sub(r'\s?\[(\d+(?:\s*,\s*\d+)*)\]', cite, t)
    def cite_key(m):
        keys = [k.strip() for k in m.group(1).split(',')]
        cites.append('~\\cite{' + ','.join(keys) + '}')
        return f'@@C{len(cites)-1}@@'
    t = re.sub(r'\s?\[([a-z]+\d{4}[a-z0-9]*(?:\s*,\s*[a-z]+\d{4}[a-z0-9]*)*)\]', cite_key, t)
    t = t.replace('\\', r'\textbackslash{}')
    for ch in '%&#_$':
        t = t.replace(ch, '\\' + ch)
    t = t.replace('{', r'\{').replace('}', r'\}')
    for a_, b_ in CHARS.items():
        t = t.replace(a_, b_)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    for i, c in enumerate(cites):
        t = t.replace(f'@@C{i}@@', c)
    for i, uu in enumerate(urls):
        t = t.replace(f'@@U{i}@@', '\\url{' + uu.rstrip('.,') + '}' + ('.' if uu.endswith('.') else ''))
    return t

def inline(t):
    # split into code / bold / italic tokens, escape plain pieces
    out = []
    for tok in re.split(r'(`[^`]+`|\*\*[^*]+?\*\*|\*[^*\s][^*]*?\*)', t):
        if not tok: continue
        if tok.startswith('`'):
            c = tok[1:-1].replace('\\', '').replace('_', r'\_').replace('--', '-{}-').replace('%', r'\%')
            out.append(r'\texttt{' + c + '}')
        elif tok.startswith('**'):
            out.append(r'\textbf{' + inline(tok[2:-2]) + '}')
        elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
            out.append(r'\emph{' + inline(tok[1:-1]) + '}')
        else:
            out.append(esc(tok))
    r = ''.join(out)
    for k, v in MATH.items():
        r = r.replace(k, v)
    return r

def refs(t):  # Table N / Figure N -> \ref
    t = re.sub(r'Table (\d)', lambda m: f'Table~\\ref{{tab:{m.group(1)}}}', t)
    t = re.sub(r'Figure (\d)', lambda m: f'Figure~\\ref{{fig:{m.group(1)}}}', t)
    return t

def fix_refs(tex): return refs(tex)

lines = src.splitlines()
out = []
title = lines[0][2:]
i = 1
# author block until first '---'
author = []
while lines[i].strip() != '---':
    if lines[i].strip(): author.append(lines[i].strip())
    i += 1
name = author[0].strip('*'); course = author[1] if len(author) > 1 else ''; code = author[2] if len(author) > 2 else ''

TABCAP = {'Type': ('tab:corr', 'Corruption types and severities (units are standard deviations of the normalised signal).'),
          'Claim': ('tab:stab', 'Stability of the main claims across two runs with different tuned preprocessing parameters.')}
body = []
pending_cap = None
in_abs = False
keywords = None
def flush_list(items):
    pass

def parse_list(i):
    """parse nested list starting at i; return (latex, new_i)"""
    stack = []  # (indent, kind)
    res = []
    cur_items = []
    while i < len(lines):
        ln = lines[i]
        m = re.match(r'^(\s*)([-*]|\d+\.) (.*)', ln)
        if m and not ln.startswith('**'):
            ind = len(m.group(1)); kind = 'itemize' if m.group(2) in '-*' else 'enumerate'
            while stack and stack[-1][0] > ind:
                res.append(r'\end{%s}' % stack.pop()[1])
            if not stack or stack[-1][0] < ind:
                stack.append((ind, kind)); res.append(r'\begin{%s}' % kind)
            res.append(r'\item ' + inline(m.group(3)))
            i += 1; continue
        if ln.strip() and re.match(r'^\s{2,}\S', ln) and stack:
            res.append(inline(ln.strip())); i += 1; continue
        break
    while stack: res.append(r'\end{%s}' % stack.pop()[1])
    return '\n'.join(res), i

i += 1
while i < len(lines):
    ln = lines[i]
    s = ln.strip()
    if not s or s == '---': i += 1; continue
    m = re.match(r'^(#{2,3}) (.*)', ln)
    if m:
        lvl = len(m.group(1)); t = m.group(2)
        if t == 'Abstract':
            body.append(r'\begin{abstract}'); in_abs = True; i += 1; continue
        if in_abs:
            body.append(r'\end{abstract}'); in_abs = False
        if t == 'References':
            body.append('\\bibliographystyle{ieeetr}\n\\bibliography{references}'); i += 1; continue
        if t.startswith('Appendix A'):
            body.append('\\appendix\n\\section{' + inline(t.split(': ', 1)[1]) + '}'); i += 1; continue
        t = re.sub(r'^\d+(\.\d+)*\.? ', '', t)
        body.append(('\\section{' if lvl == 2 else '\\subsection{') + inline(t) + '}')
        i += 1; continue
    if s.startswith('**Keywords:**'):
        body.append(r'\noindent\textbf{Keywords:} ' + inline(s[len('**Keywords:**'):].strip()))
        body.append(r'\end{abstract}'); in_abs = False; i += 1; continue
    m = re.match(r'^!\[Figure (\d)\]\((.*?)\)', s)
    if m:
        n = m.group(1); path = 'figures/' + m.group(2).split('/')[-1].replace('.png', '.pdf')
        i += 1
        while not lines[i].strip(): i += 1
        cap = lines[i].strip().strip('*'); cap = re.sub(r'^Figure \d[^:]*:\s*', '', cap)
        i += 1
        body.append('\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\linewidth]{%s}\n\\caption{%s}\n\\label{fig:%s}\n\\end{figure}'
                    % (path, refs(inline(cap)), n))
        continue
    m = re.match(r'^\*\*Table (\d): (.*)\*\*$', s)
    if m:
        pending_cap = (f'tab:{m.group(1)}', m.group(2)); i += 1; continue
    if s.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            if not re.match(r'^\|[\s:|-]+\|$', lines[i].strip()):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i += 1
        ncol = len(rows[0])
        width = [max(len(r[c]) if c < len(r) else 0 for r in rows) for c in range(ncol)]
        spec = ''.join('X' if width[c] > 28 else ('l' if c == 0 else 'c') for c in range(ncol))
        if 'X' not in spec: spec = spec  # plain tabular
        cap = pending_cap or TABCAP.get(rows[0][0]); pending_cap = None
        use_x = 'X' in spec
        env = 'tabularx' if use_x else 'tabular'
        tex = ['\\begin{table}[t]', '\\centering', '\\small']
        if cap:
            lab, ct = cap
            tex.append('\\caption{%s}' % inline(ct)); tex.append('\\label{%s}' % lab)
        tex.append(('\\begin{tabularx}{\\linewidth}{%s}' % spec) if use_x else ('\\begin{tabular}{%s}' % spec))
        tex.append('\\toprule')
        for ri, r in enumerate(rows):
            tex.append(' & '.join(inline(c) for c in r) + r' \\')
            if ri == 0: tex.append('\\midrule')
        tex.append('\\bottomrule')
        tex.append('\\end{tabularx}' if use_x else '\\end{tabular}')
        tex.append('\\end{table}')
        body.append('\n'.join(tex)); continue
    if re.match(r'^(\s*)([-*]|\d+\.) ', ln) and not ln.startswith('**'):
        t, i = parse_list(i); body.append(refs(t)); continue
    if s.startswith('(Reference formatting'):
        body.append('% ' + s); i += 1; continue
    buf = [s]; i += 1
    while i < len(lines) and lines[i].strip() and not re.match(r'^(#|\||!\[|\s*([-*]|\d+\.) |---)', lines[i]):
        buf.append(lines[i].strip()); i += 1
    body.append(refs(inline(' '.join(buf))))

doc = r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue]{hyperref}
\usepackage{url}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.1}

\title{%s}
\author{%s\\\small %s\\\small Code: \url{%s}}
\date{}

\begin{document}
\maketitle

%s
\end{document}
''' % (inline(title), inline(name), inline(course), code.replace('Code: ', ''), '\n\n'.join(body))
doc = doc.replace('@@', '@@')
open('latex/main.tex', 'w', encoding='utf-8').write(doc)
print('written', len(doc))
