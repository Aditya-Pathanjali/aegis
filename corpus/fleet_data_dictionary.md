---
title: "Fleet snapshot data dictionary"
publisher: "Aegis project (compiled from NASA sources)"
source_url: "data/samples/fleet_snapshot.csv"
---

# Fleet snapshot data dictionary

This dictionary describes the columns of the fleet snapshot dataset (SQL table `dataset`). The column order and symbols follow Table 2 of Saxena et al. (2008), the paper distributed with NASA's C-MAPSS data. The descriptions and units match Tables 1.2 and 1.3 of the NASA C-MAPSS User's Guide (NASA/TM-2007-215026).

## What the fleet snapshot is

The fleet snapshot holds the first 20 engines (unit_number 1 to 20) of NASA's C-MAPSS FD001 test set. Each row is one operating cycle of one engine. Every engine's history ends some time before it would fail, so all 20 engines are still in service at their last recorded cycle. FD001 has one operating condition (sea level) and one fault mode: high-pressure compressor (HPC) degradation. The remaining useful life of each engine is not part of the dataset.

## Identifier and setting columns

unit_number: engine identifier (1 to 20).

time_cycles: operating cycle number for that engine, starting at 1. The largest time_cycles value of an engine is its latest cycle.

setting_1, setting_2, setting_3: the three operational settings, which have a substantial effect on engine performance.

## Sensor columns

sensor_1: T2, total temperature at fan inlet, in degrees Rankine (°R).

sensor_2: T24, total temperature at LPC (low-pressure compressor) outlet, in °R.

sensor_3: T30, total temperature at HPC (high-pressure compressor) outlet, in °R.

sensor_4: T50, total temperature at LPT (low-pressure turbine) outlet, in °R.

sensor_5: P2, pressure at fan inlet, in psia.

sensor_6: P15, total pressure in bypass-duct, in psia.

sensor_7: P30, total pressure at HPC outlet, in psia.

sensor_8: Nf, physical fan speed, in rpm.

sensor_9: Nc, physical core speed, in rpm.

sensor_10: epr, engine pressure ratio (P50/P2), no unit.

sensor_11: Ps30, static pressure at HPC outlet, in psia.

sensor_12: phi, ratio of fuel flow to Ps30, in pps/psi.

sensor_13: NRf, corrected fan speed, in rpm.

sensor_14: NRc, corrected core speed, in rpm.

sensor_15: BPR, bypass ratio, no unit.

sensor_16: farB, burner fuel-air ratio, no unit.

sensor_17: htBleed, bleed enthalpy, no unit given.

sensor_18: Nf_dmd, demanded fan speed, in rpm.

sensor_19: PCNfR_dmd, demanded corrected fan speed.

sensor_20: W31, HPT (high-pressure turbine) coolant bleed, in lbm/s.

sensor_21: W32, LPT coolant bleed, in lbm/s.

## Notes for analysis

In FD001 the operating condition is the same for every cycle, so several columns barely change. Columns that stay constant carry no information about degradation.

The data contains sensor noise, so a trend over many cycles is more reliable than a single reading.
