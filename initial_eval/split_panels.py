import os
from PIL import Image
from common import FIG, OUT, LEFT, RIGHT

os.makedirs(OUT, exist_ok=True)
im = Image.open(FIG).convert('RGB')
im.crop(LEFT).save(os.path.join(OUT, 'panel_raw.png'))
im.crop(RIGHT).save(os.path.join(OUT, 'panel_enh.png'))
print('saved panel_raw.png and panel_enh.png to', OUT)
