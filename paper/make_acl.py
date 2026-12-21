#!/usr/bin/env python
"""Generate acl.tex (ACL 2027 / ARR review format) from main.tex (ICML format): preamble, title block, abstract (shared abstract.tex), Discussion / Conclusion / Limitations / Ethics, bibliography.
The body sections are shared with main.tex.   usage: python make_acl.py   (then: latexmk -pdf acl.tex)"""
import re, sys
if "--force" not in sys.argv:
    sys.exit("make_acl.py is retired: acl.tex is now edited directly (it holds the reworked intro, figures and steering text that main.tex does not). Pass --force to regenerate from the legacy main.tex and OVERWRITE acl.tex.")
m = open("main.tex").read()
TITLE = re.search(r"\\icmltitle\{(.*)\}", m).group(1)
rest = m[m.index("\\end{abstract}") + len("\\end{abstract}"):]
head = r"""\documentclass[11pt]{article}
\usepackage[review]{acl}
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{inconsolata}
\usepackage{graphicx,booktabs,longtable,amsmath,amssymb,mathtools,amsthm,xcolor,tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\usepackage[capitalize,noabbrev]{cleveref}
\newcommand{\capt}{\mathrm{cap}}
\newcommand{\R}{\mathbb{R}}
\newcommand{\lin}{\textsf{input ridge}}
\title{""" + TITLE + r"""}
\author{Anonymous ACL submission}
\emergencystretch=2em
\begin{document}
\maketitle
\begin{abstract}
\input{abstract}
\end{abstract}
"""
body = rest
i = body.index("\\section{Discussion and limitations}"); j = body.index("\\section*{Conclusion}")
disc = body[i:j]
impl = disc[disc.index("\\paragraph{Implications.}"):disc.index("\\paragraph{Limitations.}")]
lim = disc[disc.index("\\paragraph{Limitations.}") + len("\\paragraph{Limitations.}"):].strip()
k = body.index("\\section*{Impact Statement}"); b0 = body.index("\\bibliographystyle")
concl = body[j:k].replace("\\section*{Conclusion}", "\\section{Conclusion}")
ethics = body[k:b0].replace("\\section*{Impact Statement}", "\\section*{Ethical Considerations}")
body = body[:i] + "\\section{Discussion}\n" + impl + "\n" + concl + "\n\\section*{Limitations}\n" + lim + "\n\n" + ethics + body[b0:]
body = body.replace("\\bibliographystyle{icml2026}", "\\bibliographystyle{acl_natbib}")
open("acl.tex", "w").write(head + body)
print("wrote acl.tex:", TITLE)
