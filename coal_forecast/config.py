"""Experiment settings. Every value here is reported in the article (Section 2.5)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FULL = ROOT / "data" / "processed" / "us_coal_production_monthly_full.csv"
# TARGET=level: the LSTM predicts the production level (original design).
# TARGET=diff : the LSTM predicts the month-to-month change; level = previous month + predicted change.
TARGET = os.environ.get("TARGET", "level")
# PROTOCOL=r2 (default, revised protocol): identical validation months for every model (last VAL_FRAC of the
#   training MONTHS) and min-max scaling fitted on the fitting months alone (before the validation months).
# PROTOCOL=r1: original protocol (validation = last VAL_FRAC of each model's training windows; scaler on all
#   training months). Its results stay in outputs/.
PROTOCOL = os.environ.get("PROTOCOL", "r2")
# SPACE_VARIANT=wide (second revision): learning-rate upper bound raised from 0.01 to 0.1; grid gets
#   lr 0.1 as a fourth value (48 points) and every method a budget of 48. Results go to outputs_r3/.
SPACE_VARIANT = os.environ.get("SPACE_VARIANT", "base")
# ACCOUNTING=trained: GA/PSO/random keep proposing until BUDGET distinct models have been trained (repeats are
#   cached and free); the equal-proposal view is the first BUDGET proposals of the same run.
ACCOUNTING = os.environ.get("ACCOUNTING", "proposals")
MAX_PROPOSALS = 4                          # x BUDGET, safety cap for ACCOUNTING=trained
if PROTOCOL == "r1":
    OUT = ROOT / "outputs" / ("" if TARGET == "level" else TARGET)
elif SPACE_VARIANT == "wide":
    OUT = ROOT / "outputs_r3" / TARGET
else:
    OUT = ROOT / "outputs_r2" / TARGET

START, END = "1973-01-01", "2025-04-01"   # 628 monthly observations used for modelling
TEST_FRAC = 0.10                           # last 10% of the series = test set (chronological)
VAL_FRAC = 0.10                            # last 10% of training windows = validation (fitness)
HORIZON = 12                               # months forecast beyond END

SEQ_LENS = [12, 24, 36]
MAX_EPOCHS = 100
BATCH = 32
PATIENCE = 10                              # early stopping on validation loss

# search space (Table 1)
SPACE = {
    "hidden":  (16, 64),        # integer
    "layers":  (1, 2),          # integer
    "dropout": (0.2, 0.3),      # continuous
    "log_lr":  (-4.0, -2.0),    # learning rate = 10**log_lr, i.e. 0.0001 to 0.01
}

# grid search: 3 x 2 x 2 x 3 = 36 combinations -> evaluation budget for every method
GRID = {
    "hidden":  [16, 40, 64],
    "layers":  [1, 2],
    "dropout": [0.2, 0.3],
    "log_lr":  [-4.0, -3.0, -2.0],
}
BUDGET = 36

# PSO: 6 particles x 6 iterations = 36 evaluations
PSO = dict(particles=6, iterations=6, w=0.7, c1=1.5, c2=1.5, vmax_frac=0.2)
# GA: population 6 x 6 generations = 36 evaluations
GA = dict(population=6, generations=6, crossover=0.8, mutation=0.2, tournament=2, elite=1)

SEEDS = [0, 1, 2]                    # repeated runs for the stochastic optimizers

if SPACE_VARIANT == "wide":
    SPACE["log_lr"] = (-4.0, -1.0)                  # 0.0001 to 0.1
    GRID["log_lr"] = [-4.0, -3.0, -2.0, -1.0]       # 3 x 2 x 2 x 4 = 48 grid points
    BUDGET = 48
    PSO["iterations"] = 8                           # 6 particles x 8 iterations = 48
    GA["generations"] = 8                           # 6 individuals x 8 generations = 48
