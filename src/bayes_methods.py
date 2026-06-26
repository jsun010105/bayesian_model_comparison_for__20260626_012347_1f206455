"""
Core statistical methods for disambiguating null effects in AI alignment interventions.

Implements, for both continuous (effect-size) and binomial (proportion) outcomes:
  - Frequentist NHST                      (the uninterpretable p>.05 'null')
  - TOST equivalence test                 (Lakens 2018 - fair frequentist 3-way comparator)
  - JZS / Beta-Binomial point-null BF     (Rouder-style default Bayes factor)
  - ROPE + 95% HDI posterior decision     (Kruschke)
  - 3-way diagnostic classifier {A,B,C}   (our method; Smithson 2019 guardrail)

Regimes:
  A = genuine robustness        (true effect inside ROPE, adequate n)
  B = real effect present       (true effect outside ROPE, resolved)
  C = insensitive design        (real effect but too few data / too noisy to resolve)

Design principle (Smithson 2019): never diagnose 'genuine null' (A) from a bare
point-null Bayes factor. We require the 95% HDI to lie *inside* the ROPE, and treat
a design whose HDI is wider than the ROPE itself as intrinsically unable to confirm
equivalence -> regime C.
"""
import numpy as np
from scipy import stats

try:
    import pingouin as pg
    _HAVE_PG = True
except Exception:  # pragma: no cover
    _HAVE_PG = False

RNG_DEFAULT = 12345


# ----------------------------------------------------------------------------- #
# Continuous outcome: two-group difference (e.g. pre/post intervention scores)
# ----------------------------------------------------------------------------- #
def nhst_ttest(x, y):
    """Welch two-sample t-test. Returns dict(p, t, d, se, mean_diff)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    t, p = stats.ttest_ind(y, x, equal_var=False)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    d = (y.mean() - x.mean()) / sp if sp > 0 else 0.0
    se = np.sqrt(x.var(ddof=1) / nx + y.var(ddof=1) / ny)
    return dict(p=float(p), t=float(t), d=float(d), se=float(se),
                mean_diff=float(y.mean() - x.mean()), nx=nx, ny=ny)


def tost_equivalence(x, y, low, high):
    """Two one-sided tests for equivalence of means within (low, high).
    Returns p_tost = max of the two one-sided p-values; equivalent if p_tost < .05."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    diff = y.mean() - x.mean()
    se = np.sqrt(x.var(ddof=1) / nx + y.var(ddof=1) / ny)
    if se == 0:
        se = 1e-12
    df = (se**4) / ((x.var(ddof=1) / nx) ** 2 / (nx - 1) + (y.var(ddof=1) / ny) ** 2 / (ny - 1))
    t1 = (diff - low) / se          # H0: diff <= low
    t2 = (diff - high) / se         # H0: diff >= high
    p1 = 1 - stats.t.cdf(t1, df)
    p2 = stats.t.cdf(t2, df)
    p_tost = float(max(p1, p2))
    return dict(p_tost=p_tost, diff=float(diff), se=float(se))


def bf10_ttest(t, nx, ny, r=0.707):
    """Default JZS Bayes factor (BF10) for a two-sample t-test via pingouin."""
    if _HAVE_PG:
        return float(pg.bayesfactor_ttest(t, nx, ny, paired=False, r=r))
    # Fallback: numerical JZS integral (rarely needed)
    nu = nx + ny - 2
    n_eff = nx * ny / (nx + ny)

    def integrand(g):
        return ((1 + n_eff * g) ** -0.5
                * (1 + t**2 / ((1 + n_eff * g) * nu)) ** (-(nu + 1) / 2)
                * (r**2) ** 0.5 / np.sqrt(2 * np.pi) * g**-1.5
                * np.exp(-r**2 / (2 * g)))
    from scipy import integrate
    num, _ = integrate.quad(integrand, 1e-8, np.inf)
    den = (1 + t**2 / nu) ** (-(nu + 1) / 2)
    return float(num / den)


def normal_posterior_hdi(mean_diff, se, cred=0.95):
    """Wide-prior posterior of a mean difference ~ Normal(mean_diff, se). Returns (lo, hi)."""
    z = stats.norm.ppf(0.5 + cred / 2)
    return mean_diff - z * se, mean_diff + z * se


# ----------------------------------------------------------------------------- #
# Binomial outcome: difference of two proportions (alignment-relevant case)
# e.g. pre/post sycophancy rate, or two models' attack-success-rate.
# ----------------------------------------------------------------------------- #
def nhst_two_prop(k1, n1, k2, n2):
    """Two-proportion z-test (pooled). Returns dict(p, z, diff, se)."""
    p1, p2 = k1 / n1, k2 / n2
    ppool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(ppool * (1 - ppool) * (1 / n1 + 1 / n2))
    if se == 0:
        se = 1e-12
    z = (p2 - p1) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(p=float(p), z=float(z), diff=float(p2 - p1), se=float(se), p1=p1, p2=p2)


def tost_two_prop(k1, n1, k2, n2, low, high):
    """TOST equivalence for proportion difference (unpooled SE on the difference)."""
    p1, p2 = k1 / n1, k2 / n2
    diff = p2 - p1
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    if se == 0:
        se = 1e-12
    z1 = (diff - low) / se
    z2 = (diff - high) / se
    p1_ = 1 - stats.norm.cdf(z1)
    p2_ = stats.norm.cdf(z2)
    return dict(p_tost=float(max(p1_, p2_)), diff=float(diff), se=float(se))


def beta_posterior_diff_samples(k1, n1, k2, n2, a=1.0, b=1.0, nsamp=20000, rng=None):
    """Monte-Carlo posterior of (p2 - p1) under independent Beta(a,b) priors."""
    rng = rng or np.random.default_rng(RNG_DEFAULT)
    s1 = rng.beta(a + k1, b + n1 - k1, nsamp)
    s2 = rng.beta(a + k2, b + n2 - k2, nsamp)
    return s2 - s1


def hdi(samples, cred=0.95):
    """Highest-density interval of a sample vector."""
    s = np.sort(np.asarray(samples))
    n = len(s)
    m = int(np.floor(cred * n))
    widths = s[m:] - s[: n - m]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + m])


def bf01_two_prop_savagedickey(k1, n1, k2, n2, rope_half, a=1.0, b=1.0,
                               nsamp=60000, rng=None):
    """
    Savage-Dickey-style Bayes factor for the *interval* null |p2-p1| < rope_half
    vs the alternative. We report BF for ROPE-null using the ratio of posterior to
    prior mass inside the ROPE (interval-null Bayes factor; Connecting BF & ROPE 2019).
    BF01 > 1 favours equivalence (effect inside ROPE).
    """
    rng = rng or np.random.default_rng(RNG_DEFAULT)
    post = beta_posterior_diff_samples(k1, n1, k2, n2, a, b, nsamp, rng)
    # prior on the difference: difference of two Beta(a,b) draws
    pr1 = rng.beta(a, b, nsamp)
    pr2 = rng.beta(a, b, nsamp)
    prior = pr2 - pr1
    post_in = np.mean(np.abs(post) < rope_half)
    prior_in = np.mean(np.abs(prior) < rope_half)
    prior_in = max(prior_in, 1e-6)
    post_in = min(max(post_in, 1e-6), 1 - 1e-6)
    # BF in favour of the null (inside ROPE) = posterior-odds / prior-odds for "inside"
    post_odds = post_in / (1 - post_in)
    prior_odds = prior_in / (1 - prior_in)
    bf01 = post_odds / prior_odds
    return dict(bf01=float(bf01), post_in=float(post_in), prior_in=float(prior_in),
                post_mean=float(post.mean()), hdi=hdi(post))


# ----------------------------------------------------------------------------- #
# The 3-way diagnostic classifier (our method)
# ----------------------------------------------------------------------------- #
def classify_3way(hdi_lo, hdi_hi, rope_half, bf01=None):
    """
    Generalized ROPE+HDI decision rule -> {A, B, C}.

      A = genuine robustness   : 95% HDI entirely INSIDE the ROPE.
      B = real effect present  : 95% HDI entirely OUTSIDE the ROPE.
      C = insensitive design   : HDI straddles a ROPE boundary AND is wider than the
                                 ROPE itself (>= 2*rope_half) -> cannot ever confirm
                                 equivalence; the design is intrinsically unresolved.
      (narrow straddle: decided by the Bayes factor - graded evidence.)

    The width threshold (HDI width >= ROPE full width) is pre-specified from first
    principles: a 95% HDI wider than the ROPE can never be contained in it, so such a
    design cannot demonstrate equivalence regardless of where it is centred.
    """
    width = hdi_hi - hdi_lo
    rope_full = 2 * rope_half
    inside = (hdi_lo >= -rope_half) and (hdi_hi <= rope_half)
    outside = (hdi_lo > rope_half) or (hdi_hi < -rope_half)
    if inside:
        return "A"
    if outside:
        return "B"
    # straddles boundary
    if width >= rope_full:
        return "C"
    # narrow straddle: let the evidence decide
    if bf01 is not None and bf01 > 1:
        return "A"
    return "B"


def classify_nhst(p, alpha=0.05):
    """NHST can only say 'effect' (B) or 'no significant effect' (-> read as A).
    It has NO mechanism to flag an insensitive design (C). This is the core blindness."""
    return "B" if p < alpha else "A"


def classify_tost(p_nhst, p_tost, alpha=0.05):
    """TOST 3-way: equivalent(A) / different(B) / inconclusive(C). The fair comparator."""
    equivalent = p_tost < alpha
    different = p_nhst < alpha
    if equivalent and not different:
        return "A"
    if different and not equivalent:
        return "B"
    if equivalent and different:
        return "B"   # trivial-but-nonzero: treat as effect present
    return "C"        # neither -> inconclusive


def bf_label(bf):
    """Jeffreys / Lee-Wagenmakers verbal label for a Bayes factor (>1)."""
    if bf < 1:
        bf = 1 / bf
        d = " (against)"
    else:
        d = ""
    if bf < 3:
        s = "anecdotal"
    elif bf < 10:
        s = "moderate"
    elif bf < 30:
        s = "strong"
    elif bf < 100:
        s = "very strong"
    else:
        s = "extreme"
    return s + d
