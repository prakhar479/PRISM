# Paper sources (ACL 2027 submission)

- `acl.tex` is the paper. Edit it directly. It inputs `abstract.tex`, `appendix.tex`, `tables/*.tex` and `figs/*.pdf`.
- `main.tex` is the legacy ICML-format copy and is out of date; `make_acl.py` (which generated `acl.tex` from it) refuses to run without `--force`.
- Figures: TikZ/pgfplots sources in `figs_src/*.tex` (compiled to `figs/*.pdf`); matplotlib figures from `make_round2_figures.py` (calibration/splice/steering/gain-matching), `make_toy_figure.py`, `make_toy_gt_figure.py`.
- Build: `pdflatex acl && bibtex acl && pdflatex acl && pdflatex acl` (latexmk hangs on this machine).
