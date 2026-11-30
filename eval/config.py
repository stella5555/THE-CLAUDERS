"""Business rules of the challenge, kept in ONE place.

Millennium announced that a business rule will change during the event (for example the
7-day threshold or the 2-week horizon). Never hardcode these numbers elsewhere: import them.
"""
from datetime import date

DELAY_DAYS = 7        # an installment counts as delinquent at >= DELAY_DAYS days late
HORIZON_DAYS = 14     # installments due in (cutoff, cutoff + HORIZON_DAYS]
TOP_FRAC = 0.2        # share of riskiest contracts that collections can act on

# Data-dynamics switches (off = the reference rules above). Flip one and rerun the pipeline; the
# robustness harness (models/victor/stress_test.py) exercises them against real data.
REFINANCED_AS_UNPAID = False   # True: a "Refinanciada" installment is treated like any open installment
PARTIAL_AS_LATE = False        # True: an installment with a partial payment in progress counts as late
MIN_HISTORY_INSTALLMENTS = 0   # contracts with fewer installments due by the cutoff are excluded

FINAL_CUTOFF = date(2026, 11, 1)    # real submission cutoff (fecha_corte)
BACKTEST_CUTOFF = date(2026, 10, 18)  # main backtest cutoff, see eval/README.md
EXTRA_BACKTEST_CUTOFFS = (date(2026, 10, 4), date(2026, 10, 11))
