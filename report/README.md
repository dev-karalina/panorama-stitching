# Project report

Polish template for the preliminary submission (13 December 2026) and final
submission (29 January 2027). This is a student project template, not an
officially approved university form. It contains prompts, not project findings.

## Build

Use pdfLaTeX with a current TeX Live or MiKTeX installation, `latexmk` and Biber.
Install the Polish Babel language support, Latin Modern fonts, `biblatex-ieee`
and the standard packages listed in `preamble.tex`. MiKTeX also needs Perl for
`latexmk` (for example, Strawberry Perl). No Python or shell escape is needed.

From the repository root:

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build report/main.tex
```

Output: `report/build/main.pdf`. Latexmk runs Biber and repeats pdfLaTeX until
the contents, citations and references settle. Without latexmk, run from `report/`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
biber main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

For Overleaf, ZIP the contents of `report/` without `build/` or other generated
files, then choose **New Project > Upload Project**. Set `main.tex` as the main
document and pdfLaTeX as compiler. Overleaf runs Biber automatically.

## Editing

- `main.tex`: document order and all title metadata, including four author names
  and student numbers. For the final submission, change `reportStage` to
  `Wyniki końcowe implementacji i testowania` and `reportDate` to
  `29 stycznia 2027 r.`; confirm the stage wording with the course requirements.
- `preamble.tex`: shared typography, image fallback and code listing setup.
- `titlepage.tex`: one-page title layout; author names are reused in section 8.
- `sections/01_...tex` through `08_...tex`: independently editable report sections.
  Coordinate section ownership among four members and keep shared-file edits small.
- `figures/`: intentional PNG, JPEG or PDF figures. See its README for filenames.
- `assets/`: original faculty/university logo and provenance notice.
- `references.bib`: verified bibliography records, cited using `\cite{key}`.

Replace every marked Polish prompt before submission. The demonstration equation,
listing, result row and figure frames are template examples, not evidence of
implementation or experiments. Add labels after captions, use `\ref{...}` for
figures/tables/sections and `\eqref{...}` for equations. Use `~` after Polish
single-letter words to prevent line breaks. Keep UTF-8 encoding.

The `\reportImage{path}{maximum height}{Polish placeholder}` helper preserves
image proportions and uses the enclosing width, including full-width panoramas.
Missing future figures compile as labeled boxes; the bundled institutional logo
is required. Bibliography titles retain the original publication language.

## References and provenance

Reviewed on 12 December 2026:

- Primary: [WUT Report Template](https://www.overleaf.com/latex/templates/wut-report-template/cydyfktsqhhk)
  by Tymon Żarski, crediting Artur M. Brodzki and Piotr Woźniak. Inspected its
  exposed `main.tex` and rendered PDF. It supplied the visual reference for the
  institution/course/title/authors/supervisor/date hierarchy. Its gallery license
  says “Other (as stated in the work)”; no class code or bundled assets were copied.
- Secondary: [WUT-Thesis](https://github.com/ArturB/WUT-Thesis), GPL-3.0,
  by Artur M. Brodzki and Piotr Woźniak. Inspected `src/wut-thesis.cls` and the
  [linked Overleaf example](https://www.overleaf.com/latex/templates/wut-thesis/vfvvdqztfqbt).
  It informed the serif type, 25 mm margins, restrained captions and numeric IEEE
  bibliography. The current repository and older Overleaf example differ; neither
  thesis-specific declarations nor their class code are included here.
- [Faculty website](https://www.elka.pw.edu.pl/): verified the institutional name
  and obtained the original logo; see [asset notice](assets/NOTICE.md).
- [Project report guidelines](https://www.ia.pw.edu.pl/~tkruk/latex.php): access
  attempted, but the server returned HTTP 500. Compliance with this inaccessible
  page could not be checked; confirm course-specific requirements before submission.
- The SSIM entry is verified against [PubMed record 15376593](https://pubmed.ncbi.nlm.nih.gov/15376593/),
  including authors, journal, pages and DOI. Add further verified sources as needed.

The lightweight implementation uses standard `article`, 12 pt Latin Modern,
single-sided A4 pages and 25 mm margins. It omits the thesis binding offset,
large central seal, blank verso pages and degree declarations. Page 1 is the
unnumbered title page; visible Arabic numbering starts at 2 in the contents.
Generated outputs are ignored; source files and intentional PDF assets are not.
