# Publication tools

Run from the repository root using Python 3.12 and a disposable environment.
Install the optional production dependencies first. Use absolute paths outside
the checkout for all inputs, exports, proofs and logs.

```sh
umask 077
PUB=analyses/trialwise/publication
python -m pip install -r "$PUB/requirements.txt"
PYTHONPATH=analyses/trialwise python -m pytest -q "$PUB"
python "$PUB/figures.py" --release "$CORE" --cohort "$GROUP" --motion "$TERMS" \
    --schedule "$SCHEDULE" --output "$FIGURES" --preview "$EMBED"
python "$PUB/verify_tables.py" "$RELEASE_PARENT" "$ROW_INDEX" "$CSV_DIRECTORY"
python "$PUB/word_ranges.py" "$SOURCE" "$CLEAN" "$TRACKED"
```

Use the frozen aggregate release containing the tab-separated counts, stay
margins, reward, RSA and transfer tables, a plotted-value index and SHA256SUMS.
Supply the actual cohort label and motion model explicitly. The behavioral
margins use the schedule specification. Their denominators must agree with the
selected cohort. The schedule JSON has a timing array in event order and two
objects named points and letters. Each has outcomes in column order, example
and probabilities (one row of percentages per deck). Verify it independently
against the archived program. The task glyphs are schematic.

The renderer writes editable SVG text and geometry, then renders a lossless
RGB TIFF at 180 mm and 1200 ppi. The optional preview directory receives
separate PNGs rendered from the SVG for use in documents. Install Arial or
Liberation Sans locally. Check type, axis ranges and pagination visually.

The table verifier expects the external row index with a leading numeric key,
release directory, TSV filename and line number including the header. Each CSV
key must match one external row. It checks scalar results and confidence limits
against that row, plus reported Holm adjustments, including the pooled trend
family. It does not estimate new effects or recover underlying observations.

Use Package on a verified file copy and Editor.replace on specific existing
paragraphs. Pass an author to Editor for revision markup. Existing fields and
hyperlinks are boundaries. Changes spanning fields or complex runs require
individual inspection. The comparison checks both readings of tracked body
text, Zotero codes and results, and the shared replacement image parts.
It does not compare page layout. Keep text edits, source packages and all
study-specific settings outside version control.

## Aggregate panel set

The optional renderer uses a separate directory for each frozen release and
the signed cell export. Validate the latter against its external index first.
Use a schedule JSON as above, with a palette object mapping each game to
three verified deck colors in display order. The examples depict a left
choice followed by a repeat in the first game and a right choice in the
second. The arrow in the run illustration indicates a correlation.

```sh
python "$PUB/render_panels.py" --core "$CORE" --reward "$REWARD" \
    --context "$CONTEXT" --forecast "$FORECAST" --cells "$CORRELATIONS" \
    --schedule "$SCHEDULE" --group "$GROUP" --motion "$TERMS" \
    --subset "$GLM_COHORT" --behavior "$CHOICE_COHORT" \
    --figures "$FIGURES" --embed "$EMBED"
```

The command verifies release manifests and expects a single dated
conventional-model export in the reward release. It uses named selectors,
rejects missing or ambiguous cells, and leaves both directional off-diagonal
blocks intact. Only unit self-correlations in pooled matrices receive a
slash. Each cell carries the input record key as an SVG element ID.
The export is editable SVG plus 600 ppi lossless RGB TIFF at 180 mm.
The separately rasterized embedding files are for document assembly.
Keep all production inputs, derived figures and document contents outside
this checkout.

Pass --feedback-products to render_panels.py to replace the ordered trend
panel with cross-run products of spatially centered mean feedback estimates
from the same verified release. The visual region uses a separate scale.
The default retains the earlier trend plot for reproducibility.
