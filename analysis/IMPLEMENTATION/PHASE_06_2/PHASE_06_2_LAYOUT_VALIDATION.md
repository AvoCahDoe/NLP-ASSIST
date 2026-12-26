# Phase 06.2 - Layout validation report

**Date:** 2026-12-12  
**Native engine:** `pdfplumber` 0.11.11 geometry + documented heuristics.  
**Optional engines:** Docling and Table Transformer interfaces only — no weights, no automatic download.

---

## 1. Real results

| Fixture | Pages | Elements | TABLE | TITLE | HEADER | FOOTER | FIGURE | RTL pages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_text.pdf` | 2 | 13 | 0 | 2 | 0 | 0 | 0 | 0 |
| `table_native.pdf` | 1 | 18 | 1 | 1 | 0 | 0 | 0 | 0 |
| `multipage_native.pdf` | 3 | 15 | 0 | 3 | 3 | 3 | 0 | 0 |
| `scanned_simulated.pdf` | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| `arabic_rtl.pdf` | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 1 |

All bboxes, page dimensions and table cells come from the PDF geometry; none are synthesised.

---

## 2. Tables

`table_native.pdf` produces exactly one `TABLE`:

- source `pdfplumber`;
- bbox present;
- 5 rows, 3 columns;
- first cell `Région`, last row first cell `Total`;
- `incomplete=false`;
- selected from real ruled lines only; aligned text is never promoted to a table.

If cells are missing or rows irregular, the table is still emitted with `incomplete=true` and a `TABLE_PARTIAL` warning. Tables are capped by `max_tables_per_page`, `max_table_rows` and `max_table_columns`.

---

## 3. Text blocks and reading order

- Text elements carry real bboxes (`x0`, `top`, `x1`, `bottom`) and font sizes.
- Reading order is assigned incrementally; the test asserts the order is strictly non-decreasing.
- A `TITLE` needs font size >= 1.3 x page median, >= 12 pt, top 45% of the page and <= 160 characters. Evidence is stored in `metadata.title_evidence`.
- A `LIST` needs a bullet (`-`, `•`, `*`, `·`) or a number prefix (`1.`, `1)`); evidence is stored in `metadata.list_evidence`.
- Everything else that cannot be supported becomes `UNKNOWN`, never a guessed class.

### Two-column page

`native_text.pdf` page 2 is a real two-column page. `pdfplumber.extract_text_lines()` merges both columns into one visual line, so M03 splits each line at character gaps wider than 5% of page width, reconstructs spaces inside each run, then clusters element `x0` positions.

Result: two columns, all left-column elements before all right-column elements, columns numbered 0 and 1, warning `READING_ORDER_HEURISTIC: 2 colonnes detectees, direction=ltr`.

A centred title is not treated as a column: a cluster must contain at least two elements to count as a column.

### RTL order

When the page text is Arabic-dominant, `reading_direction` is `rtl` and columns are traversed right-to-left. `arabic_rtl.pdf` reports `pages_rtl=1`.

---

## 4. Header and footer

HEADER/FOOTER is assigned only when **the same normalised text repeats** in the top 8% or bottom 8% of at least two pages.

`multipage_native.pdf` has:

- header `En-tête répété PDF NLP Assistant` on pages 1-3 → 3 `HEADER` elements with `repetition_pages=[1,2,3]`;
- footer `Pied de page répété — PDF NLP Assistant` on pages 1-3 → 3 `FOOTER` elements.

A one-off line in the same zone is **not** labelled HEADER/FOOTER.

---

## 5. Figures

Embedded images become `FIGURE` with the real image bbox. `scanned_simulated.pdf` produces one figure element. An image without a usable bbox becomes `UNKNOWN` with reason `IMAGE_WITHOUT_BBOX`, not a fabricated figure.

---

## 6. Optional engines

### Docling

`DoclingAdapter.status()` on this machine:

| Field | Value |
|---|---|
| `enabled` | false (`pdf.enable_docling=false`) |
| `installed` | false |
| `models_present` | false |
| `available` | false |
| `automatic_download` | false (in refusal details) |

`POST /documents/{id}/layout` with `engine=docling` returns **503 `LAYOUT_ENGINE_UNAVAILABLE`**. No model is downloaded and no result is invented.

### Table Transformer

`TableTransformerAdapter.status()`: `transformers`/`torch` absent, weights absent, `available=false`. `detect()` raises `LAYOUT_ENGINE_UNAVAILABLE` with `validated=false`. This is an integration interface only, as required.

---

## 7. Limitations

- Layout classes are heuristics over `pdfplumber` geometry, not a trained model.
- Multi-column detection depends on clear whitespace gutters; overlapping columns or shaded backgrounds may be merged.
- A heading with body-level font size will remain `TEXT`, which is intentional.
- Real Arabic multi-column newspapers have not been tested.
- Docling/Table Transformer outputs are unvalidated because the dependencies and weights are absent.
