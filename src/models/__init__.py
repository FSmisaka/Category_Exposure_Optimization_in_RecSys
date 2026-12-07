"""PyTorch baselines for feature crossing and sequential recommendation."""

from .autoint import AutoInt
from .caser import Caser
from .dcn import DCN
from .deepfm import DeepFM
from .dien import DIEN
from .din import DIN
from .sasrec import SASRec
from .wide_deep import WideDeep


MODEL_CLASSES = {
    "wide_deep": WideDeep,
    "dcn": DCN,
    "deepfm": DeepFM,
    "autoint": AutoInt,
    "din": DIN,
    "dien": DIEN,
    "sasrec": SASRec,
    "caser": Caser,
}
