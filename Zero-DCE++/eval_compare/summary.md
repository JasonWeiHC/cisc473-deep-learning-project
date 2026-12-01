# Evaluation results

Mean ± sample std across seeds. Raw has no seeds.

### Visibility and image quality

| Method | Mean luminance | Gain over input |
|---|---|---|
| raw | 0.1390 | 0.0000 |
| baseline | 0.4332 | 0.2942 |
| signal | 0.4262 | 0.2872 |

### Signal colour fidelity: all (68 boxes)

| Method | Chroma shift | Hue shift (deg) | Washed out | Saturation | Clipped rate | Lamp luminance |
|---|---|---|---|---|---|---|
| raw | 0.0000 | 0.0000 | 0.0000 | 0.3051 | 0.5607 | 0.7586 |
| baseline | 0.1228 | 17.7005 | 0.5740 | 0.1322 | 0.6890 | 0.9029 |
| signal | 0.1161 | 17.0108 | 0.5104 | 0.1458 | 0.6861 | 0.8977 |

### Signal colour fidelity: red (29 boxes)

| Method | Chroma shift | Hue shift (deg) | Washed out | Saturation | Clipped rate | Lamp luminance |
|---|---|---|---|---|---|---|
| raw | 0.0000 | 0.0000 | 0.0000 | 0.4404 | 0.3609 | 0.5771 |
| baseline | 0.2021 | 24.9558 | 0.4202 | 0.2108 | 0.4710 | 0.8174 |
| signal | 0.1970 | 24.2611 | 0.3928 | 0.2195 | 0.4790 | 0.8127 |

### Signal colour fidelity: yellow (2 boxes)

| Method | Chroma shift | Hue shift (deg) | Washed out | Saturation | Clipped rate | Lamp luminance |
|---|---|---|---|---|---|---|
| raw | 0.0000 | 0.0000 | 0.0000 | 0.3065 | 0.8500 | 0.8994 |
| baseline | 0.1176 | 2.0647 | 0.9432 | 0.0580 | 0.9000 | 0.9778 |
| signal | 0.1165 | 2.7020 | 0.8932 | 0.0610 | 0.9000 | 0.9767 |

### Signal colour fidelity: green (37 boxes)

| Method | Chroma shift | Hue shift (deg) | Washed out | Saturation | Clipped rate | Lamp luminance |
|---|---|---|---|---|---|---|
| raw | 0.0000 | 0.0000 | 0.0000 | 0.1990 | 0.7017 | 0.8932 |
| baseline | 0.0609 | 10.5475 | 0.6867 | 0.0747 | 0.8485 | 0.9659 |
| signal | 0.0527 | 10.6151 | 0.5906 | 0.0926 | 0.8369 | 0.9601 |

### State classification: hsv classifier

| Method | Accuracy | Macro-F1 | Recall red | Recall yellow | Recall green |
|---|---|---|---|---|---|
| raw | 0.9118 | 0.8989 | 0.9655 | 1.0000 | 0.8649 |
| baseline | 0.5882 | 0.6520 | 0.5172 | 0.5000 | 0.6486 |
| signal | 0.6471 | 0.6806 | 0.5517 | 0.5000 | 0.7297 |

**raw: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 28.0 | 0.0 | 1.0 | 0.0 |
| yellow | 0.0 | 2.0 | 0.0 | 0.0 |
| green | 0.0 | 1.0 | 32.0 | 4.0 |

**baseline: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 15.0 | 1.0 | 1.0 | 12.0 |
| yellow | 0.0 | 1.0 | 0.0 | 1.0 |
| green | 0.0 | 0.0 | 24.0 | 13.0 |

**signal: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 16.0 | 1.0 | 1.0 | 11.0 |
| yellow | 0.0 | 1.0 | 0.0 | 1.0 |
| green | 0.0 | 0.0 | 27.0 | 10.0 |

### State classification: cnn classifier

| Method | Accuracy | Macro-F1 | Recall red | Recall yellow | Recall green |
|---|---|---|---|---|---|
| raw | 0.8971 | 0.7421 | 0.8621 | 0.5000 | 0.9459 |
| baseline | 0.7353 | 0.4996 | 0.5862 | 0.0000 | 0.8919 |
| signal | 0.7500 | 0.5116 | 0.6207 | 0.0000 | 0.8919 |

**raw: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 25.0 | 1.0 | 3.0 | 0.0 |
| yellow | 1.0 | 1.0 | 0.0 | 0.0 |
| green | 1.0 | 1.0 | 35.0 | 0.0 |

**baseline: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 17.0 | 1.0 | 11.0 | 0.0 |
| yellow | 1.0 | 0.0 | 1.0 | 0.0 |
| green | 2.0 | 2.0 | 33.0 | 0.0 |

**signal: confusion matrix (mean count over seeds)**

| true \ predicted | red | yellow | green | unknown |
|---|---|---|---|---|
| red | 18.0 | 1.0 | 10.0 | 0.0 |
| yellow | 1.0 | 0.0 | 1.0 | 0.0 |
| green | 2.0 | 2.0 | 33.0 | 0.0 |

Note: chroma shift is also what the `signal` variant is trained to minimise, so judge it together with hue shift, washed-out rate and classification. Raw has zero shift by definition.
