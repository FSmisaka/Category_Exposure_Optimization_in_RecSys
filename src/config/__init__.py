"""Model configuration lookup by CLI name."""

from . import autoint, caser, dcn, deepfm, dien, din, sasrec, wide_deep


MODELS = {
    "wide_deep": wide_deep.CONFIG,
    "dcn": dcn.CONFIG,
    "deepfm": deepfm.CONFIG,
    "autoint": autoint.CONFIG,
    "din": din.CONFIG,
    "dien": dien.CONFIG,
    "sasrec": sasrec.CONFIG,
    "caser": caser.CONFIG,
}
