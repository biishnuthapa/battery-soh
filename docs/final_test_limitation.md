# Final-test limitation: no fresh cells with the development label

**Development label:** capacity of a constant ~2 A discharge at 24 °C, after a 1.5 A CC / 4.2 V CV
charge (NASA cells B0005, B0006, B0007, B0018).

## What was checked
- **Other cells in the NASA Battery Data Set (B0025–B0056).** Same charge protocol, but every
  unused cell has a different label condition: 4 A or square-wave discharges at 24 °C, or 2 A
  discharges only at 43–44 °C or 4 °C. B0036 matches but was used during development.
  The final test therefore used the 4 A cells (B0033, B0034, 24 °C sessions of B0038–B0040)
  and reports trend and offset only.
- **NASA Randomized Battery Usage data (28 cells, 18650).** Uses the same 1.5 A CC / 4.2 V CV
  charge and includes periodic reference charge/discharge cycles for state of health.
  Not checked in detail: the reference-discharge current and the cell model would have to match
  the development label before it could be used. Not used in this project.
  - https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk
  - https://arxiv.org/pdf/2102.00837 (describes the shared charge protocol)
- **Oxford Battery Degradation Dataset 1.** Different cell and protocol; it has its own profile
  and is used as the second development dataset, not as a fresh test for the NASA profile.

## What this means for the results
- R1 (MAE ≤ 3 SOH pts) and R2 are met on **development** results only (NASA 2.00, Oxford 0.39).
- On fresh cells with 4 A labels, estimates track the fade only moderately (r = 0.60–0.65 on
  B0033/B0034), sit about 15–16 points above the labels, and fall more slowly than the labels.
  Part of the offset is due to the 4 A label; the data cannot say how much.
- R3 (coverage) fails on development data (NASA B0006 78.3 %, Oxford OX4 76.1 %) and cannot be
  tested on the fresh cells.
- Accuracy on new cells is therefore **not demonstrated**.

## Possible next step (not done)
Check whether the Randomized Battery Usage reference cycles use a ~2 A constant discharge at room
temperature. If they do, run `scripts/final_test.py` unchanged on those cells.
