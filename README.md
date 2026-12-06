# Can Every Trail in the Forest of Compiègne Be Traversed in 24 Hours?

> **Computer Vision, Graph Theory (Chinese Postman Problem), and Endurance Feasibility Study**  
> *Université de Technologie de Compiègne (UTC) — Course NP90 (Spring 2024)*

<p align="center">
  <img src="data/maps/partie_graphe.jpg" alt="Compiègne Forest & Studied Graph Sector" width="48%"/>
  &nbsp;
  <img src="report/figures/zoom_foret.jpeg" alt="HSV-Segmented Trail Network Mask (Zoom)" width="48%"/>
</p>

## Overview

The **Forest of Compiègne** (*Forêt domaniale de Compiègne*) is one of France's largest state-owned forests (~14,400 hectares), structured around a dense historical network of octagonal intersections (*carrefours*), royal avenues, forestry lanes (*layons*), and winding footpaths.

This project answers an applied operational research question: **Is it physically, mechanically, and legally possible to traverse every single trail in the Forest of Compiègne at least once within a single 24-hour window?**

Because real-world trail networks contain dead-ends and odd-degree intersections, simply summing individual trail lengths underestimates the true distance required for a continuous tour. We combine **raster image processing** (to measure the full trail network and its uncertainties) with **graph theory** (modeling the **Chinese Postman Problem** using Dijkstra's shortest-path algorithm) and **empirical off-road telemetry** to reach a rigorous quantitative conclusion.

---

## Key Results at a Glance

| Stage | Metric | Result | Uncertainty | Method |
| :--- | :--- | :---: | :---: | :--- |
| **1. Spatial Domain** | Studied forest area (incl. clearings) | **163.55 km²** | ± 8.38 km² | RGBA alpha-channel pixelimetry (41.7 MP map) |
| **2. Trail Extraction** | Cumulative end-to-end trail length ($D$) | **1,059.4 km** | ± 110.6 km | HSV thresholding + 3.60 km trail calibration |
| **3. Route Inspection** | Extrapolated Chinese Postman upper bound ($P$) | **1,479.6 km** | ± 13.7 km | Dijkstra + greedy odd-degree pairing (×17 sector scale) |
| **3. Route Inspection** | **Best-estimate full-forest tour ($C$)** | **1,339.5 km** | **± 46.0 km** | Weighted estimator $C = \frac{2P + D}{3}$ |
| **4. 24h Feasibility** | Minimum required 24-hour average speed | **55.81 km/h** | ± 1.92 km/h | Continuous 24h motion without stops |
| **4. 24h Feasibility** | Top-6 French Enduro Championship avg speed | **53.36 km/h** | ± 0.93 km/h | 2022 FFMoto Quimper Cross-Country (170 km) |

**Conclusion:** Even with an elite Enduro motorcycle racer riding non-stop, traversing every trail of the Forest of Compiègne in under 24 hours is **impossible**—falling short of the required 55.8 km/h average before even accounting for night visibility, navigation on non-cyclical trails, refueling, rider fatigue, and French Forestry Code (*Article L163-13*) restrictions on motorized vehicles.

---

## Methodology & Pipeline

### 1. Forest Surface Area via Alpha-Channel Pixelimetry (`src/surface_area.py`)
* Extracted the state forest boundary (retaining internal clearings to preserve graph connectivity) from a high-resolution OpenStreetMap export ($8,383 \times 4,973\text{ px} = 41,688,659\text{ px}$).
* Calibrated pixel area against the map's $500\text{ m}$ scale bar ($152\text{–}160\text{ px}$ depending on stroke width $\implies 0.25\text{ km}^2 \equiv 24,352 \pm 1,248\text{ px}^2$).
* Counted non-transparent pixels in the PNG alpha channel to obtain **$163.55 \pm 8.38\text{ km}^2$** (consistent with the official $144.1\text{ km}^2$ area excluding clearings).

### 2. HSV Trail Segmentation & Uncertainty Propagation (`src/trail_segmentation.py`)
* Implemented a vectorized RGB-to-HSV conversion (`convertir_hsv`) and isolated trail pixels via multi-channel thresholding ($H \le 0.35$, $S \le 0.70$, $V \le 0.70$).
* Quantified segmentation error across **15 manually counted $10 \times 10\text{ px}$ sample patches**, yielding a mean relative error of **$9.5\%$ per 100 trail pixels**.
* Calibrated pixel-to-kilometer conversion on an isolated $3.60\text{ km}$ reference trail (`data/maps/Foret-test.jpg` $\to 3,930 \pm 373\text{ px}$) and propagated uncertainties logarithmically to obtain **$D = 1,059.4 \pm 110.6\text{ km}$**.

### 3. Graph Modeling & Chinese Postman Solver (`src/chinese_postman.py`)
<p align="center">
  <img src="report/figures/Graphe_a_resoudre.png" alt="Non-Eulerian Graph with Odd Vertices" height="190"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="report/figures/graphe_resolu.png" alt="Eulerianized Graph after Shortest-Path Pairing" height="190"/>
</p>

* Modeled trail intersections as vertices $S$ and trail segments as weighted undirected edges $A$ (distances in meters), formulating the problem as the **Chinese Postman Problem** (*Route Inspection Problem*).
* By Euler's theorem, a connected graph admits a closed walk traversing every edge exactly once if and only if every vertex has **even degree**. When odd-degree vertices exist, edges along shortest paths between pairs of odd vertices must be traversed twice.
* Implemented **Dijkstra's shortest-path algorithm** (`Dijkstra`) alongside:
  * An **exact bitmask dynamic programming matcher** (`exact_chinese_postman_distance`) for small graphs (verifying the Chapter 3.4 benchmark graph optimal tour of `25`).
  * A **greedy nearest-odd-neighbor pairing heuristic** (`distance_liaison_impaire`) avoiding the $(2k - 1)!!$ combinatorial explosion on large forest subgraphs.
* Digitized a representative central sector of the forest (~$1/17$ of total trail pixels: **110 intersections, 202 trail segments, 46 odd-degree vertices**) yielding a sector tour of **$87,033 \pm 808\text{ m}$** ($68,316\text{ m}$ of unique trails + $18,717\text{ m}$ of required backtracking), and extrapolated to the full forest (**$C = 1,339.5 \pm 46.0\text{ km}$**).

### 4. 24-Hour Transport Mode Evaluation (`src/transport_feasibility.py`)
| Transport Mode | Benchmark Speed | Max 24h Distance | Feasible? | Limiting Factor |
| :--- | :---: | :---: | :---: | :--- |
| **Walking** (adult avg) | 4.65 km/h | 111.6 km | No | Covers <9% of the tour (~12 days continuous) |
| **Running** (runner avg) | 10.07 km/h | 241.7 km | No | Physiologically impossible over 24h |
| **Horseback** (gallop) | 21–27 km/h | ~576 km | No | Equine endurance & tight forest turns |
| **Electric MTB** | 25.00 km/h | 600.0 km | No | EU pedal-assist speed cap + battery range |
| **Pro Cycling** (TdF record) | 42.03 km/h | 1,008.7 km | No | Road record (Vingegaard 2022), unsustainable off-road |
| **Enduro Motorcycle** | 53.36 ± 0.93 km/h | 1,280.7 km | **No** | Below 55.8 km/h target + refueling, night & legal ban |

---

## Repository Structure

```text
utc-np90-compiegne-forest/
├── run_analysis.py                  # Single-command CLI reproducing all 4 stages of the study
├── requirements.txt                 # Python dependencies (numpy, matplotlib, Pillow)
├── src/
│   ├── surface_area.py              # Ch. 1: Alpha-channel pixelimetry & surface uncertainty
│   ├── trail_segmentation.py        # Ch. 2 & Annex B: HSV segmentation & 3.60 km calibration
│   ├── chinese_postman.py           # Ch. 3–4 & Annex A: Dijkstra & Chinese Postman solvers
│   └── transport_feasibility.py     # Ch. 5: Enduro race telemetry & 24h speed evaluation
├── data/
│   ├── maps/                        # High-resolution OpenStreetMap rasters & calibration masks
│   │   ├── foret.jpg                # Full OpenStreetMap capture (8383x4973)
│   │   ├── foret_uniquement.png     # Isolated Compiègne forest with alpha channel
│   │   ├── Foret-test.jpg           # Isolated 3.60 km calibration trail
│   │   └── partie_graphe.jpg        # Highlighted central sub-sector used for graph modeling
│   └── graph/
│       └── forest_subgraph.json     # Weighted undirected graph G = (S, A) of the forest sector
└── report/
    ├── main.tex                     # Original full report in French (LaTeX)
    └── figures/                     # Diagrams, handwritten graph maps, and benchmark charts
```

---

## Getting Started

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Complete Analysis Pipeline
```bash
python3 run_analysis.py
```

### 3. Run Individual Modules
```bash
# Chapter 1: Forest surface area from alpha channel
python3 -m src.surface_area

# Chapter 2: HSV trail isolation & length calibration (optionally save binary mask or plot HSV channels)
python3 -m src.trail_segmentation --save-mask trail_mask_output.png

# Chapters 3–4: Chinese Postman benchmark & Compiègne forest sector extrapolation
python3 -m src.chinese_postman

# Chapter 5: 24-hour transport & Enduro race speed analysis
python3 -m src.transport_feasibility
```

---

## Academic Context & Authors

This project was carried out in **Spring 2024** as part of the **NP90** scientific inquiry course at the **Université de Technologie de Compiègne (UTC)**. The original report (written in French) is available in [`report/main.tex`](report/main.tex).

* **Authors:** Lucile Brossaud, Mathilde Chaberty, Marie Lacroix, **Valentin Lieppe**
* **Institution:** Université de Technologie de Compiègne (UTC)
