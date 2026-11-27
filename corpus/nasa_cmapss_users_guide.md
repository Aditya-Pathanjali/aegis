---
title: "User's Guide for the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)"
publisher: "NASA Glenn Research Center (NASA/TM-2007-215026; Frederick, DeCastro and Litt, 2007)"
source_url: "https://ntrs.nasa.gov/citations/20070034949"
---

# NASA C-MAPSS User's Guide (excerpts)

Excerpts from NASA Technical Memorandum NASA/TM-2007-215026, sections 1.1, 3.0 and 3.2, and Tables 1.1 and 1.2. NASA's Technical Reports Server marks the report as public use permitted. Tables are reformatted as lists.

## 1.1 Background

C-MAPSS stands for 'Commercial Modular Aero-Propulsion System Simulation' and it is a tool for the simulation of a realistic large commercial turbofan engine. In addition to the engine model (called the 90K because it is produces about 90,000 lb of thrust), the package includes an atmospheric model capable of operation at (i) altitudes from sea level to 40,000 ft, (ii) Mach numbers from 0 to 0.90, and (iii) sea-level temperatures from –60 to 103 °F.

The inputs are fuel flow and a set of 13 health-parameter inputs that allow the user to simulate the effects of faults and deterioration in any of the engine's five rotating components (fan, LPC, HPC, HPT, and LPT).

A comprehensive control system is included that consists of (i) a fan-speed controller for which the user specifies the throttle-resolver angle (TRA), (ii) three high-limit regulators that prevent the engine from exceeding its design limits for core speed, engine-pressure ratio, and HPT exit temperature, (iii) a fourth limit regulator that prevents the static pressure at the HPC exit from going too low, (iv) acceleration and deceleration limiters for the core speed.

## Table 1.1: inputs to the 90K engine model

Fuel flow (Wf). Fan efficiency, flow and pressure-ratio modifiers. LPC efficiency, flow and pressure-ratio modifiers. HPC efficiency, flow and pressure-ratio modifiers. HPT efficiency and flow modifiers. LPT efficiency and flow modifiers.

## Table 1.2: output variables and units

Nf: physical fan speed, rpm. Nc: physical core speed, rpm. epr: engine pressure ratio (P50/P2).

P21: total pressure at fan outlet, psia. T21: total temperature at fan outlet, °R. P24: total pressure at LPC outlet, psia. T24: total temperature at LPC outlet, °R.

P30: total pressure at HPC outlet, psia. T30: total temperature at HPC outlet, °R. P40: total pressure at burner outlet, psia. T40: total temperature at burner outlet, °R.

P45: total pressure at HPT outlet, psia. T48: total temperature at HPT outlet, °R. P50: total pressure at LPT outlet, psia. T50: total temperature at LPT outlet, °R.

W21: fan flow, pps. Fn: net thrust, lbf. Fg: gross thrust, lbf. SmFan, SmLPC, SmHPC: fan, LPC and HPC stall margins.

NRf: corrected fan speed, rpm. NRc: corrected core speed, rpm. P15: total pressure in bypass-duct, psia. PCNfR: percent corrected fan speed. Ps30: static pressure at HPC outlet, psia. phi: ratio of fuel flow to Ps30, pps/psi.

## 3.0 Simulating the response to faults and deterioration

Generally faults and deterioration in turbine engines are modeled by adjusting independent parameters associated with each component. These adjustments can also be used to represent engine-to-engine variation. They tend to shift the engine performance away from nominal. Deterioration is a slow process that occurs due to use; faults occur rapidly, although the resulting shift may be similar to that caused by deterioration. There are 13 health parameters in the 90K engine used to represent faults and/or deterioration.

## 3.2 Simulating deterioration

In the health-parameter subsystem, we change the step function input to a ramp with a negative slope that simulates an overall deterioration level that increases with time. We will run the simulation for 40 sec, using a slope of –0.001, which will give a total deterioration level of –0.04, or a decrease of 4 percent in all the components.

We see that the fuel flow increases steadily, along with phi, and T48, while epr, thrust, and Ps30 decrease. Although the simulation was run over a 40-sec interval, we can translate time into deterioration level because a constant rate of deterioration (0.1 percent/sec) was used.
