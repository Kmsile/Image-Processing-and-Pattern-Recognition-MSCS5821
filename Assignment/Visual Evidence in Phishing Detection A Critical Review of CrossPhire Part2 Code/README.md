# Screenshot text-recovery pipeline — code for Part 2

Code for Part 2 of the report *Visual Evidence in Phishing Detection: A Critical Review of CrossPhire and a Screenshot Text-Recovery Pipeline* (Digital Image Processing and Pattern Recognition, Taibah University).

The pipeline finds the text lines in a full-resolution webpage screenshot. It handles both polarities (dark-on-light and light-on-dark), and can then read each line with Tesseract OCR.

## Files

| File | What it does | Report |
| --- | --- | --- |
| `pipeline.py` | The pipeline: luminance, Sauvola thresholding with integral images on the image and its negative, frame removal, closing, connected components, region descriptors, line grouping, polarity test, and OCR of the detected lines | Sections 2.2–2.3 |
| `experiments.py` | Synthetic benchmark with exact ground truth, ablation, Sauvola runtime study, Phish360 run, figures | Section 2.4, Tables 4–6, Figures 2–4 |
| `ocr_eval.py` | Recognition stage: CER and word recall on synthetic pages, comparison with OCR on the whole screenshot, Phish360 OCR against the HTML text | Section 2.4, Tables 7–8 |
| `diagram.py` | Pipeline block diagram | Figure 1 |
| `results/` | The CSV/JSON results and figures used in the report | — |

## Requirements

- Python 3.10 or later (tested with 3.14), plus the packages in `requirements.txt`:

  ```
  pip install -r requirements.txt
  ```

- **For the OCR stage only:** Tesseract 5 with the English model (tested with 5.4.0).
  - The code looks for it in this order: the `TESSERACT_CMD` environment variable, the `PATH`, `C:\Program Files\Tesseract-OCR`, and `%LOCALAPPDATA%\Programs\Tesseract-OCR`.
- **For the real-page experiments:** the Phish360 dataset.
  - Pass the folder that contains `test/` with `--data`, or set `PHISH360_DIR`.
  - The default is `data/Phish360` next to the code.
- **Fonts:** synthetic pages are rendered with Windows system fonts (Arial, Segoe UI, Tahoma, Verdana, Calibri, Times New Roman).

## Running

One screenshot. This prints the number of text regions and the time per stage, and optionally saves an overlay (blue = dark-on-light, orange = light-on-dark):

```
python pipeline.py screenshot.png overlay.png
```

Reproduce the report's results. Outputs go to `results/`.

```
python experiments.py synth --pages 60
python experiments.py timing --data PATH\TO\Phish360
python experiments.py real --n 150 --data PATH\TO\Phish360
python experiments.py figures --data PATH\TO\Phish360
python ocr_eval.py all --pages 60 --n 150 --data PATH\TO\Phish360
python diagram.py
```

The synthetic experiments do not need Phish360.

## Seeds

- The thresholds and rules were tuned only on development pages generated with seed 2026.
- Every reported synthetic result uses held-out pages generated with seed 2027.
- The Phish360 sample of 75 phishing and 75 legitimate test pages is drawn with seed 7.
