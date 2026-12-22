from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BUNDLED_SOURCE = _HERE.parent / "P-pruning-main"
PRUNING_SOURCE = (_BUNDLED_SOURCE if _BUNDLED_SOURCE.is_dir()
                  else _HERE.parents[1] / "shared" / "pruning" / "extended")

MODEL = 'vinai/phobert-base-v2'
FAMILY = 'phobert'
MAX_LENGTH = 256
STRIDE = 64
MAX_QUESTION_TOKENS = 64
MAX_ANSWER_TOKENS = 100
N_BEST = 20
