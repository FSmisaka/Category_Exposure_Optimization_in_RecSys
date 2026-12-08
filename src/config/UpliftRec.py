"""KuaiRec report protocol (sections 5.2 and 5.3)."""

LOG_SEEDS = (42, 71, 103, 137, 211)
TOP_K = 10
LOG_POOL_SIZE = 50
USER_POOL_LIMIT = 1000
RESPONSE_GROUPS = 5
WEIGHT_GRID = (0., .002, .005, .01, .025, .05, .1, .2, .4, 1.)
WEIGHT_GRIDS = {"mtef": WEIGHT_GRID, "ehg": WEIGHT_GRID}
FIT = dict(response_neighbors=30, propensity_neighbors=50,
           propensity_floor=.01, min_slates=5)
