Build: xelatex main.tex (twice) or latexmk -xelatex main.tex
Regenerate data figures: cd figs && python3 make_figures.py
Numerical checks of the claims in the text: python3 figs/verify.py
Fonts: Latin Modern (OpenType). Requires XeLaTeX.
