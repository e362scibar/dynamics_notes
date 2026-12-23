# dynamics_notes

Personal memo notes on **high-energy electron beam dynamics in accelerators**, organized by topic. Each topic is kept as

- a Jupyter notebook (computations and derivations, with sympy; English only),
- a LaTeX document (typeset to PDF; English and Japanese), and
- PowerPoint slides (generated from the LaTeX content; English and Japanese).

Math and figures are shared between the two languages; only prose and labels differ.

## Layout

| Path | Contents |
|---|---|
| `topics/<topic>/` | One directory per topic: `<topic>.py` (notebook), `main.tex` (LaTeX), `figures/` |
| `common/documents.toml` | Document numbers `YYYY-NNN` of the topics. `common/documents.bib` is generated from it |
| `topics/README.md` | Topic index and conventions |
| `common/tex/` | Shared LaTeX preamble and bilingual macros |
| `common/slides/` | Shared `python-pptx` generator, run once per topic and language |
| `common/python/` | Shared Python package `dynamics_common` (sympy helpers, utilities) |
| `common/references/` | Reference index (`README.md`) and BibTeX database (`references.bib`). PDFs are local only, not committed |
| `build/<topic>/` | Generated PDFs and slide decks, named by document number, for example `2026-001-en.pdf` (not tracked) |
| `environment.yml` | Conda environment `dynamics_notes` (Python 3.14) |
| `AGENTS.md` | Working rules for AI coding agents |

## Setup

```bash
conda env create -f environment.yml
conda activate dynamics_notes
```

The LaTeX build also needs a TeX distribution (TeX Live or MacTeX) providing `latexmk`, `lualatex`, and `luatexja`.

Enable the notebook output filter once per clone (`.gitattributes` already routes `*.ipynb` through it):

```bash
nbstripout --install
```

## Workflow

Run commands from the repository root. Every topic has a document number `YYYY-NNN` ([common/documents.toml](common/documents.toml)) that is used to cite it and in the output file names.

- **Notebook**: edit `topics/<topic>/<topic>.py`, then run `jupytext --sync topics/<topic>/<topic>.py`. Symbolic work uses sympy.
- **LaTeX document**: `latexmk -lualatex` with `\memolang` set to `en` or `ja`. Commands and conventions are in [common/tex/README.md](common/tex/README.md).
- **Slides**: `python common/slides/build_slides.py --topic <topic> --lang en|ja`, after the LaTeX build of the same language. Details are in [common/slides/README.md](common/slides/README.md).

Build outputs go to `build/<topic>/` (for example `2026-001-en.pdf`). The commands for building every topic are in [AGENTS.md](AGENTS.md).

## Topics

The topics follow one thread: from the equations of motion of an electron in a magnetic lattice to the maps that propagate a particle through it, and then to the linear optics built on those maps. The full index, with the document number, notebook, LaTeX source, and status of each topic, is in [topics/README.md](topics/README.md). The topics so far fall into four groups:

- **Equations of motion**: canonical equations in curvilinear (Frenet-Serret) coordinates and their expansion to second order, third order, and the exact solution for the Hamiltonian truncated at third order (2026-001, 003, 006, 010).
- **Transfer maps**: linear, second-order, and third-order maps of a drift, a sector dipole, and a quadrupole, plus linear maps at a fixed momentum deviation, the exact sector bend, and a symplectic perturbative solution for the combined-function magnet (2026-002, 004, 007, 011, 012, 013).
- **Lie maps**: Lie-map representation of the basic elements and its monomial factorization into closed-form symplectic maps (2026-008, 009).
- **Linear optics**: dispersion, Courant-Snyder parameters, the closed-orbit Green function, and the Green functions of the tune shift and beta-function change caused by a thin quadrupole, the response of the dispersion to a thin quadrupole and a thin skew quadrupole, and to a single steering kick (2026-005, 014, 015, 016, 017, 018).

Planned topics include radiation damping and nonlinear dynamics (sextupoles, dynamic aperture).

## 日本語概要

加速器における高エネルギー電子ビームのダイナミクスに関するメモである。トピックごとにディレクトリを分け、各トピックに Jupyter Notebook（sympy による導出、英語のみ）、LaTeX 文書（英語・日本語）、PowerPoint スライド（英語・日本語）を置く。トピックの一覧は [topics/README.md](topics/README.md)、ビルド手順は上の Workflow から各 README を参照すること。

- 日本語の文章は だ・である調で書く。です・ます調は使わない（詳細は [AGENTS.md](AGENTS.md)）。
- 参考文献は [common/references/README.md](common/references/README.md) に索引がある。PDF は手元にのみ置き、git には含めない。
- 文書番号 `YYYY-NNN` は変更も再利用もしない。台帳は [common/documents.toml](common/documents.toml) である。
- コミットは明示的に依頼された場合にのみ行う。

## License

- Source code (Python, notebook `.py` files, `environment.yml`, build scripts): [GPL-3.0-or-later](LICENSE).
- Documents, slides, figures, and narrative text in notebooks: [CC BY 4.0](LICENSES/CC-BY-4.0.txt).

Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center). See [LICENSING.md](LICENSING.md) for the full policy.

日本語: ソースコードは GPL-3.0-or-later、文書・スライド・図などは CC BY 4.0 である。詳細は [LICENSING.md](LICENSING.md) を参照すること。
