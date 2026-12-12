# RhizoFit

RhizoFit measures the root anatomy of polyarch cereals (validated on maize, sorghum and pearl
millet) on bright-field micrographs of freehand cross-sections. It needs no training data and no annotation.
Images with bright walls on a dark background (laser ablation tomography, dark field,
fluorescence) are recognised and inverted automatically.

From one image it returns:

- the tissue boundaries (pith, vascular cylinder, endodermis, inner and outer cortex,
  rhizodermis), with bootstrap confidence intervals;
- the number of cells in each tissue, including the cells the segmentation missed;
- the metaxylem vessels (count, areas, diameters) and the total xylem vessel area;
- the number of cortical cell files and the aerenchyma fraction of the cortex, with the lacunae
  that look like preparation losses (open tears, cortex detached from the stele, isolated gaps
  against the endodermis) reported apart;
- a histological rendering of the section, step-by-step images, charts and CSV tables.

## How it works

The analysis is anchored on the ring of metaxylem vessels. Its outer envelope defines an
elliptical coordinate rho (rho = 1 on the ring), and the section is unwrapped along rho. A
regular ring of aerenchyma lacunae, whose ragged outlines set it apart from the convex vessel
lumens, is not taken for the metaxylem, nor is a ring of round pith cells nested inside the
vessels: an enclosing ring with larger lumens, better centred on the section, takes precedence. Tissue
boundaries are change points of two radial profiles measured without segmentation: wall
darkness and the stereological mean intercept of the cells. Cells are then segmented between
the walls. Each tissue is counted from the density of its segmented cells (by lumens in the
stele, by its perimeter for the endodermis), and torn or blurred parts of the section are
completed from the healthy parts of the same layers. Cortical lacunae are checked against the
pattern of lysigenous aerenchyma (several radial channels in the mid cortex, sparing the
innermost cortical layer and the outer cortex); those that break it are reported as probable
preparation losses rather than aerenchyma.

The method is described in the accompanying article.

## Domain of validity

- Polyarch roots with a ring of at least three metaxylem vessels. The method was validated on
  maize, sorghum and pearl millet and should apply to rice. Thin-walled roots with a single large
  central vessel (wheat) are also accepted, but this case has not been validated.
- Bright-field images with dark walls on a bright slide. Images with bright walls on a dark
  background (e.g. laser ablation tomography) are inverted automatically.
- Dicotyledons are out of scope. When no centred ring of vessels is found, the image is not
  analysed and an explicit message is returned.

## Installation

Python 3.10 or later.

```bash
pip install .
```

## Usage

Command line:

```bash
python -m rhizofit section.jpg --pixel-size 1.266 --out results.zip
```

`--pixel-size` is in micrometres per pixel; without it, lengths and areas are given in pixels.
The zip holds the images, the charts and the tables (CSV and JSON).

Python:

```python
import rhizofit

result = rhizofit.analyze('section.jpg', pixel_size_um=1.266)
for table in result['tables']:
    print(table['title'], table['columns'], table['rows'])
```

`rhizofit.analyse_section(image, pixel_size_um)` returns the intermediate state (label map,
zone masks, anchor ellipse, boundaries, ...) for further analysis.

Every image is resampled so that the root is about 766 px across before analysis, and all
results are converted back to the original image. An analysis takes about 20 s on a laptop.

## Web app

The `web/` folder is a static web page that runs the same package in the browser with
[Pyodide](https://pyodide.org): the image stays on the user's computer, and nothing needs to be
installed. The GitHub Actions workflow `pages.yml` packs the package (`tools/build_web.py`) and
publishes the page with GitHub Pages. To try it locally:

```bash
python3 tools/build_web.py
python3 -m http.server 8000 --directory web
```

then open http://localhost:8000.

Results in the browser can differ by a few cells from a local run, because Pyodide ships its
own versions of OpenCV, NumPy and scikit-image.

## Package layout

| Module | Role |
|---|---|
| `segmentation.py` | section outline, cell walls, cells, stele, vessel candidates |
| `masks.py`, `cells.py`, `radial.py` | elementary steps of the segmentation |
| `anchor.py` | metaxylem ring search and scoring |
| `boundaries.py` | elliptical frame, radial profiles, tissue boundaries |
| `photometry.py` | correction of uneven illumination and weak contrast |
| `recovery.py` | second pass on the cortex (faint cells, lacunae) |
| `census.py` | cell counts by territory density and by lumens |
| `damage.py` | torn and out-of-focus regions, completion of the counts |
| `cell_files.py` | number of cortical cell files |
| `vessels.py` | half-height lumen edge of the vessels |
| `render.py` | histological figure |
| `analysis.py` | the analysis of one section |
| `report.py` | images, charts, tables and zip archive |

## Tests

```bash
python -m pytest tests
RHIZOFIT_TEST_IMAGE=section.jpg RHIZOFIT_TEST_PIXEL_SIZE=1.266 python -m pytest tests
```

The second command also runs the full analysis on a micrograph of your own.

## License

MIT, see [LICENSE](LICENSE).
