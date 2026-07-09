"""Carrier-owner prepaid balance pricing — fixed platform constants.

These are deliberately code constants (not env-configurable): they are the
platform's published screening prices and the minimum top-up amount. Change
them here in a deploy, not via environment overrides. Amounts are integer cents.
"""

# Amount debited from the owner's balance per screening run.
MVR_PRICE_CENTS = 950  # MVR pull — $9.50
PSP_PRICE_CENTS = 1000  # PSP report (FMCSA) — $10.00
# Clearinghouse limited query is no longer billed. Leaving this at 0 makes
# `_debit_screening(kind="ch")` a no-op (it returns early on amount <= 0), so
# no ledger debit/refund is recorded — the query still runs. Restore a positive
# value here to re-enable charging.
CH_PRICE_CENTS = 0  # Clearinghouse limited query — not charged

# Minimum allowed top-up.
MIN_TOPUP_CENTS = 5000  # $50.00

# Auto top-up: minimum time between charge attempts for one account. Guards a
# repeatedly-declining saved card from being charged on every screening run.
AUTO_TOPUP_COOLDOWN_SECONDS = 6 * 3600  # 6 hours
