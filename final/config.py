import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# big stuff lives outside git (see .gitignore); override with BDD_NIGHT=/some/path
DATA = os.environ.get('BDD_NIGHT', os.path.join(ROOT, 'data', 'bdd_night'))
RUNS = os.environ.get('RUNS_DIR', os.path.join(ROOT, 'runs'))
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(ROOT, 'results', 'final'))
WEIGHTS = os.path.join(ROOT, 'final', 'weights')

ZERO_DCE_PP = os.path.join(WEIGHTS, 'zero_dce_pp_epoch99.pth')  # official release
SCALE = 8          # curve net runs on a 1/8 downsampled frame; 1280x720 divides cleanly by 8
TRAIN_DIV = 2      # train on 640x360 with the curve net at scale SCALE//TRAIN_DIV -> it sees the same 160x90 input as at test time
MIN_SIDE = 8       # lights smaller than this on the short side are too small to judge colour
COLOURS = ['red', 'yellow', 'green']
SEEDS = [1, 2, 3]
