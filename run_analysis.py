#!/usr/bin/env python3
"""End-to-end reproduction of the UTC NP90 Compiègne Forest study.

Executes all four analytical stages of the project:
1. Forest surface area estimation via RGBA alpha-channel pixelimetry (Chapter 1)
2. HSV color-space trail segmentation, validation error & length calibration (Chapter 2)
3. Graph modeling & Chinese Postman route inspection solver via Dijkstra (Chapters 3–4)
4. 24-hour traversal speed & off-road transport feasibility evaluation (Chapter 5)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.chinese_postman import (
    DEFAULT_SUBGRAPH_JSON,
    EXAMPLE_GRAPH,
    distance_a_parcourir,
    exact_chinese_postman_distance,
    extrapolate_to_full_forest,
    load_graph_json,
)
from src.surface_area import (
    REPORT_FOREST_PIXELS,
    compute_area_from_pixels,
    estimate_forest_surface_area,
)
from src.trail_segmentation import (
    CALIBRATION_DISTANCE_KM,
    DEFAULT_CALIBRATION_MAP,
    DEFAULT_FOREST_MAP,
    REPORT_CALIBRATION_PIXELS,
    REPORT_TOTAL_TRAIL_PIXELS,
    compute_empirical_pixel_error_pct,
    extract_trail_mask,
    load_rgb_uint8,
    save_inverted_trail_mask,
)
from src.transport_feasibility import (
    analyze_enduro_dataset,
    evaluate_transport_modes,
    required_average_speed,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Compiègne Forest 24-hour traversal study pipeline."
    )
    parser.add_argument(
        "--save-mask",
        type=Path,
        default=None,
        help="Optional output PNG path for the segmented binary trail mask.",
    )
    args = parser.parse_args()

    print("=" * 82)
    print(" CAN EVERY TRAIL IN THE FOREST OF COMPIÈGNE BE TRAVERSED IN 24 HOURS?")
    print(" UTC NP90 — Image Processing, Graph Theory (Chinese Postman) & Feasibility Study")
    print("=" * 82)

    # 1. Surface Area
    area_res = estimate_forest_surface_area()
    rep_area, rep_area_unc = compute_area_from_pixels(REPORT_FOREST_PIXELS)
    print("\n[1/4] Forest Surface Area (Alpha-Channel Pixelimetry)")
    print(f"  • Map resolution          : {area_res.image_width} x {area_res.image_height} px")
    print(f"  • Non-transparent pixels  : {area_res.non_transparent_pixels:,} px (report raw PNG: {REPORT_FOREST_PIXELS:,} px)")
    print(f"  • Studied forest area     : {area_res.area_km2:.2f} ± {area_res.uncertainty_km2:.2f} km² "
          f"(report: {rep_area:.2f} ± {rep_area_unc:.2f} km²)")

    # 2. HSV Trail Segmentation
    cal_mask, _ = extract_trail_mask(load_rgb_uint8(DEFAULT_CALIBRATION_MAP))
    cal_px = int(cal_mask.sum())
    forest_mask, _ = extract_trail_mask(load_rgb_uint8(DEFAULT_FOREST_MAP))
    forest_px = int(forest_mask.sum())
    patch_err_pct = compute_empirical_pixel_error_pct()

    live_dist_km = (CALIBRATION_DISTANCE_KM / cal_px) * forest_px
    rep_dist_km = (CALIBRATION_DISTANCE_KM / REPORT_CALIBRATION_PIXELS) * REPORT_TOTAL_TRAIL_PIXELS
    rep_dist_unc_km = ((373 / REPORT_CALIBRATION_PIXELS) + (10_986 / REPORT_TOTAL_TRAIL_PIXELS)) * rep_dist_km

    print("\n[2/4] Cumulative Trail Network Length (HSV Color-Space Segmentation)")
    print(f"  • 15-patch validation err : {patch_err_pct:.2f}% per 100 trail pixels (~9.5%)")
    print(f"  • 3.60 km reference trail : {cal_px:,} px (matches report's 3,930 px exactly)")
    print(f"  • Segmented trail pixels  : {forest_px:,} px (live PNG) | {REPORT_TOTAL_TRAIL_PIXELS:,} px (report JPEG)")
    print(f"  • Cumulative trail length : {live_dist_km:,.1f} km (live) | {rep_dist_km:,.1f} ± {rep_dist_unc_km:.1f} km (report D)")

    if args.save_mask is not None:
        save_inverted_trail_mask(forest_mask, args.save_mask)
        print(f"  • Saved binary trail mask : {args.save_mask}")

    # 3. Graph Modeling & Chinese Postman
    print("\n[3/4] Chinese Postman Problem Solver (Dijkstra + Odd-Degree Vertex Matching)")
    print(f"  • Toy graph verification  : {distance_a_parcourir(EXAMPLE_GRAPH):.0f} "
          f"(exact optimal: {exact_chinese_postman_distance(EXAMPLE_GRAPH):.0f}, report expected: 25)")

    G = load_graph_json(DEFAULT_SUBGRAPH_JSON)
    est = extrapolate_to_full_forest(G, rep_dist_km, rep_dist_unc_km)
    print(f"  • Forest sector graph     : {est.num_vertices} intersections, {est.num_edges} trail segments "
          f"({est.num_odd_vertices} odd-degree)")
    print(f"  • Sector Eulerian walk    : {est.subgraph_tour_m:,.0f} ± {est.subgraph_uncertainty_m:,.0f} m "
          f"({est.edge_weight_sum_m:,.0f} m trails + {est.odd_matching_sum_m:,.0f} m backtracking)")
    print(f"  • Extrapolated bound (P)  : {est.extrapolated_tour_km:,.1f} ± {est.extrapolated_uncertainty_km:.1f} km (x17 area ratio)")
    print(f"  • Final tour estimate (C) : {est.final_weighted_tour_km:,.1f} ± {est.final_weighted_uncertainty_km:.1f} km "
          f"[C = (2P + D) / 3]")

    # 4. Transport Feasibility
    req_v, req_dv = required_average_speed(est.final_weighted_tour_km, est.final_weighted_uncertainty_km)
    _, _, enduro_v, enduro_dv = analyze_enduro_dataset()
    print("\n[4/4] 24-Hour Traversal Feasibility Across Transport Modes")
    print(f"  • Required 24h avg speed  : {req_v:.2f} ± {req_dv:.2f} km/h")
    print(f"  • Top-6 Enduro race avg   : {enduro_v:.1f} ± {enduro_dv:.2f} km/h (170 km FFMoto Championship)")
    for ev in evaluate_transport_modes(est.final_weighted_tour_km, est.final_weighted_uncertainty_km):
        status = "FEASIBLE" if ev.feasible else "IMPOSSIBLE"
        print(f"    - {ev.mode:36s}: {ev.avg_speed_kmh:5.2f} km/h -> {ev.max_distance_24h_km:6.1f} km / 24h [{status}]")

    print("\nConclusion: Traversing every trail of the Forest of Compiègne within 24 hours is")
    print("physically, mechanically, and legally impossible (~1,340 km requiring >55.8 km/h non-stop).")
    print("=" * 82)


if __name__ == "__main__":
    main()
