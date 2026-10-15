"""Carrier-owner prepaid balance pricing — fixed platform constants.

These are deliberately code constants (not env-configurable): they are the
platform's published screening prices and the minimum top-up amount. Change
them here in a deploy, not via environment overrides. Amounts are integer cents.
"""

# Amount debited from the owner's balance per screening run.
PSP_PRICE_CENTS = 1000  # PSP report (FMCSA) — $10.00 (real price, no added fee)
# Clearinghouse limited query is no longer billed. Leaving this at 0 makes
# `_debit_screening(kind="ch")` a no-op (it returns early on amount <= 0), so
# no ledger debit/refund is recorded — the query still runs. Restore a positive
# value here to re-enable charging.
CH_PRICE_CENTS = 0  # Clearinghouse limited query — not charged

# --- MVR pricing ---------------------------------------------------------
# MVR is priced per state: the total debited is the state's MVRcheck report
# price (the real price, no added fee). `mvr_price_cents()` computes the total
# from a driver's 2-letter license state at order time (see `_debit_screening`).
#
# State prices are the published MVRcheck per-report prices
# (https://mvrcheck.com/mvr-pricing/), keyed by USPS 2-letter code, in cents.
# The flat TazWorks fee was removed: leaving this at 0 keeps `mvr_price_cents()`
# returning just the state price. Restore a positive value here to re-add a fee.
TAZWORKS_MVR_FEE_CENTS = 0  # No fee added on top of MVR — real price only

# Fallback when a driver's license state is missing/unknown (an edge case — an
# MVR normally can't be ordered without a state). Median-ish state price so we
# never undercharge.
MVR_DEFAULT_STATE_PRICE_CENTS = 1995  # $19.95

MVR_STATE_PRICE_CENTS: dict[str, int] = {
    "AL": 1995,  # Alabama — $19.95
    "AK": 1995,  # Alaska — $19.95
    "AZ": 1795,  # Arizona — $17.95
    "AR": 2095,  # Arkansas — $20.95
    "CA": 1595,  # California — $15.95
    "CO": 1795,  # Colorado — $17.95
    "CT": 2995,  # Connecticut — $29.95
    "DE": 3595,  # Delaware — $35.95
    "DC": 2595,  # District of Columbia — $25.95
    "FL": 1895,  # Florida — $18.95
    "GA": 1795,  # Georgia — $17.95
    "HI": 3395,  # Hawaii — $33.95
    "ID": 2095,  # Idaho — $20.95
    "IL": 2995,  # Illinois — $29.95
    "IN": 1995,  # Indiana — $19.95
    "IA": 1895,  # Iowa — $18.95
    "KS": 2695,  # Kansas — $26.95
    "KY": 1595,  # Kentucky — $15.95
    "LA": 2895,  # Louisiana — $28.95
    "ME": 1800,  # Maine — $18.00
    "MD": 2495,  # Maryland — $24.95
    "MA": 1900,  # Massachusetts — $19.00
    "MI": 2495,  # Michigan — $24.95
    "MN": 1695,  # Minnesota — $16.95
    "MS": 2495,  # Mississippi — $24.95
    "MO": 1595,  # Missouri — $15.95
    "MT": 1800,  # Montana — $18.00
    "NE": 2495,  # Nebraska — $24.95
    "NV": 1800,  # Nevada — $18.00
    "NH": 2795,  # New Hampshire — $27.95
    "NJ": 2195,  # New Jersey — $21.95
    "NM": 1795,  # New Mexico — $17.95
    "NY": 1800,  # New York — $18.00
    "NC": 2100,  # North Carolina — $21.00
    "ND": 1500,  # North Dakota — $15.00
    "OH": 1795,  # Ohio — $17.95
    "OK": 3995,  # Oklahoma — $39.95
    "OR": 2295,  # Oregon — $22.95
    "PA": 3995,  # Pennsylvania — $39.95
    "RI": 3295,  # Rhode Island — $32.95
    "SC": 1995,  # South Carolina — $19.95
    "SD": 1695,  # South Dakota — $16.95
    "TN": 1895,  # Tennessee — $18.95
    "TX": 1895,  # Texas — $18.95
    "UT": 2095,  # Utah — $20.95
    "VT": 2995,  # Vermont — $29.95
    "VA": 1800,  # Virginia — $18.00
    "WV": 2195,  # West Virginia — $21.95
    "WI": 1700,  # Wisconsin — $17.00
    "WA": 2395,  # Washington — $23.95
    "WY": 2295,  # Wyoming — $22.95
}


def mvr_price_cents(license_state: str | None) -> int:
    """Total debited for an MVR run: the state MVRcheck price (real price).

    ``license_state`` is a driver's 2-letter USPS license state. Missing or
    unrecognized states fall back to ``MVR_DEFAULT_STATE_PRICE_CENTS`` so a
    stray value never undercharges. Always returns a positive amount.
    """
    code = (license_state or "").strip().upper()[:2]
    state_cents = MVR_STATE_PRICE_CENTS.get(code, MVR_DEFAULT_STATE_PRICE_CENTS)
    return state_cents + TAZWORKS_MVR_FEE_CENTS


# Minimum allowed top-up.
MIN_TOPUP_CENTS = 5000  # $50.00

# Auto top-up: minimum time between charge attempts for one account. Guards a
# repeatedly-declining saved card from being charged on every screening run.
AUTO_TOPUP_COOLDOWN_SECONDS = 6 * 3600  # 6 hours

# One manual top-up at a time per account: while a top-up younger than this is
# still ``pending`` (its charge is at Stripe), a second request is refused. The
# charge normally settles in a few seconds; the window only has to outlast a
# slow one, and it bounds how long a top-up abandoned mid-flight can block the
# next attempt.
TOPUP_IN_FLIGHT_SECONDS = 120

# A top-up still ``pending`` after the in-flight window is checked against
# Stripe by the reconciliation sweep. If Stripe has no record of a charge for it
# (or the charge never completed) by this age, the top-up is marked failed.
TOPUP_UNCONFIRMED_GIVE_UP_SECONDS = 30 * 60
