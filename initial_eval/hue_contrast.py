import colorsys
from common import load, crops, mask, LIGHTS

a = load()
for name in list(LIGHTS)[:3]:  # distant ones are too small to say much
    X, Y = crops(a, *LIGHTS[name])
    m = mask(X)
    for tag, img in (('raw', X), ('enh', Y)):
        avg = img[m].mean(0)
        h, s, _ = colorsys.rgb_to_hsv(*avg)
        # lamp vs everything else in the crop, rough stand-in for how much the light pops
        bg = img[~m].max(-1).mean()
        print(f"{name:28s} {tag} meanRGB {(avg * 255).round(0)} hue {h * 360:.0f} deg  S {s:.2f}  "
              f"lamp/bg V ratio {img[m].max(-1).mean() / bg:.2f}")
