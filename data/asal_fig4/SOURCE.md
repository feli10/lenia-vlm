# ASAL Figure 4 frames

Source: Kumar et al., "Automating the Search for Artificial Life with Foundation Models", arXiv:2412.17799v2 (16 May 2025),
page 9, Figure 4 ("Discovered temporal target simulations", NCA substrate).

`row1.jpg`, `row2.jpg`, `row3.jpg` are the three images embedded in the PDF, extracted unchanged with
`pdfimages -f 9 -l 9 -j` (JPEG, 2842 x 360 px each, 454 ppi). Copying them to this repo added a C2PA (content
credentials) block to each file's header, so the file bytes differ from the extraction, but the decoded pixels are
identical (md5 of the RGB pixels, checked 12-10: row1 abe1119b..., row2 0ecc97dd..., row3 7d9d7aca...). Each row holds 8 frames at simulation timesteps
0, 32, ..., 224, separated by black borders about 5 px wide; `scripts/fig4_score.py` cuts them at the borders
(measured 12-10: frames at x = [5, 355), [360, 709), [714, 1064), [1069, 1419), [1423, 1773), [1778, 2128),
[2133, 2482), [2487, 2837), y = [5, 355)), 1 px inside each edge.

- Row 1: "one biological cell" (labels over t = 0-96), then "two biological cells" (t = 128-224).
- Row 2: the row-1 simulation from a different initial state (several circles).
- Row 3: "self-replicating molecules", "cells floating in primordial soup", "predator-prey dynamics",
  "alien animals roaming around", each label over two frames (t = 0-32, 64-96, 128-160, 192-224).

Used only to score ASAL's own result with our CLIP order measure (reproduction check, 12-10).
