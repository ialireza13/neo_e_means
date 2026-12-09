"""e-means recipe: scaling laws and the cosine step schedule.

Ported from faiss/contrib/e_means/base.py (Meta Platforms, MIT license) so that
NEO-e-means uses exactly the batch size, initial step and schedule of e-means.
``tests/test_recipe.py`` checks these against the installed faiss copy.
"""

import math

ALPHA_MIN_FACTOR = 0.1      # epsilon of Equation 5
CHECK_UNUSED_EVERY = 5      # revival period (Algorithm 1, line 9)
INIT_USAGE = 2.0 ** -16     # initial EMA mass N_j (paper: 1e-10)
UNUSED_THRESHOLD = 0.1      # mass-based revival tau
REMOVAL_THRESHOLD = 0.3     # cost-based revival tau_R
SPLIT_GAIN = 2.0 / math.pi  # Gaussian half-mean split gain
AUTO_QUALITY_MAX_D = 16

BATCH_LAWS = {
    "throughput": (0.014486, -0.023788, 1.028066, 0.900220),
    "quality": (0.00181075, -0.023788, 1.028066, 0.900220),
}
ALPHA_LAW = (1.1171, -0.5596, 0.9644, -0.4310, -0.1379)


def round_power_of_two(value):
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def step_law(n, k, nepochs, batch_size):
    c, ak, ab, an, at = ALPHA_LAW
    alpha0 = c * k ** ak * batch_size ** ab * n ** an * nepochs ** at
    return min(max(alpha0, 1e-4), 1.0)


def resolve_batch_law(batch_law, d):
    if batch_law != "auto":
        return batch_law
    return "quality" if d <= AUTO_QUALITY_MAX_D else "throughput"


def resolve_recipe(n, k, d, nepochs, batch_law="auto", batch_size=None, alpha0=None):
    """Return (batch_size, alpha0) exactly as e-means resolves them."""
    law = resolve_batch_law(batch_law, d)
    if batch_size is None:
        c, bk, bn, bt = BATCH_LAWS[law]
        batch_size = round_power_of_two(c * k ** bk * n ** bn * nepochs ** bt)
        if law == "throughput":
            batch_size = min(batch_size, round_power_of_two(n / 2))
        else:
            batch_size = min(batch_size, n // 2)
        batch_size = max(1, min(batch_size, n))
    else:
        batch_size = min(int(batch_size), n)
    if alpha0 is None:
        alpha0 = step_law(n, k, nepochs, batch_size)
    return batch_size, float(alpha0)


def epoch_rows(n, nepochs):
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def scheduled_alpha(alpha0, step, total_steps):
    """Equation 5: cosine anneal from alpha0 to 0.1 * alpha0."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)
