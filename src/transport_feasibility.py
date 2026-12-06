"""Chapter 5: 24-Hour Traversal Speed & Transport Mode Feasibility Analysis.

Computes the minimum average speed required to traverse the entire Compiègne forest
trail network in 24 hours and evaluates human, animal, and motorized off-road transport
modes, including statistical analysis of the 2022 French Enduro Championship dataset.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

# Top 6 finisher times (HH:MM:SS.ss) from the 2022 Championnat de France des Régions
# d'Endurance Tout-Terrain (Quimper — 17 laps x 10 km = 170 km), Table 5.1 of the report.
ENDURO_TOP6_TIMES_STR: list[str] = [
    "3:07:02.42",
    "3:08:10.49",
    "3:08:34.27",
    "3:10:45.52",
    "3:13:32.67",
    "3:18:46.21",
]
ENDURO_RACE_DISTANCE_KM = 170.0
TIME_LIMIT_HOURS = 24.0


@dataclass(frozen=True)
class TransportEvaluation:
    """Feasibility summary for a single transport mode over 24 hours."""

    mode: str
    avg_speed_kmh: float
    speed_uncertainty_kmh: float
    max_distance_24h_km: float
    feasible: bool
    notes: str


def parse_race_time_to_hours(time_str: str) -> float:
    """Convert a race timestamp ``H:MM:SS.ss`` into decimal hours."""
    hours_s, minutes_s, seconds_s = time_str.split(":")
    return int(hours_s) + int(minutes_s) / 60.0 + float(seconds_s) / 3600.0


def analyze_enduro_dataset(
    times_str: list[str] = ENDURO_TOP6_TIMES_STR,
    race_distance_km: float = ENDURO_RACE_DISTANCE_KM,
) -> tuple[float, float, float, float]:
    """Compute mean race duration, mean absolute deviation, and Enduro average speed.

    Returns
    -------
    tuple[float, float, float, float]
        ``(mean_hours, uncertainty_hours, speed_kmh, speed_uncertainty_kmh)``
    """
    hours = [parse_race_time_to_hours(t) for t in times_str]
    mean_h = sum(hours) / len(hours)
    mad_h = sum(abs(h - mean_h) for h in hours) / len(hours)
    speed_kmh = race_distance_km / mean_h
    speed_unc_kmh = speed_kmh * (mad_h / mean_h)
    return mean_h, mad_h, speed_kmh, speed_unc_kmh


def required_average_speed(
    target_distance_km: float = 1339.5,
    distance_uncertainty_km: float = 46.024,
    hours: float = TIME_LIMIT_HOURS,
) -> tuple[float, float]:
    """Compute minimum required average speed (km/h) and uncertainty over ``hours``."""
    speed = target_distance_km / hours
    speed_unc = speed * (distance_uncertainty_km / target_distance_km)
    return speed, speed_unc


def evaluate_transport_modes(
    target_distance_km: float = 1339.5,
    distance_uncertainty_km: float = 46.024,
) -> list[TransportEvaluation]:
    """Compare candidate forest transport modes against the 24-hour traversal target."""
    req_speed, _ = required_average_speed(target_distance_km, distance_uncertainty_km)
    _, _, enduro_speed, enduro_unc = analyze_enduro_dataset()

    candidates = [
        ("Walking (average adult)", 4.65, 0.0, "Covers <10% of the network; ~12 days continuous"),
        ("Running (average runner)", 10.07, 0.0, "Physiologically impossible to sustain for 1,340 km"),
        ("Horseback riding (gallop)", 24.0, 3.0, "21–27 km/h gallop; unsustainable & unsafe on tight turns"),
        ("Electric MTB (EU legal limit)", 25.0, 0.0, "Pedal-assist capped at 25 km/h by regulation"),
        ("Pro Cycling (Tour de France record)", 42.03, 0.0, "J. Vingegaard 2022 road average; lower off-road"),
        (
            "Enduro Motorcycle (FFMoto top-6 avg)",
            enduro_speed,
            enduro_unc,
            "Closest contender, but below threshold even before refueling/night/legal limits",
        ),
    ]

    results: list[TransportEvaluation] = []
    for name, speed, unc, notes in candidates:
        results.append(
            TransportEvaluation(
                mode=name,
                avg_speed_kmh=speed,
                speed_uncertainty_kmh=unc,
                max_distance_24h_km=speed * TIME_LIMIT_HOURS,
                feasible=(speed + unc) >= req_speed,
                notes=notes,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 24-hour Compiègne forest traversal feasibility across transport modes."
    )
    parser.add_argument("--distance-km", type=float, default=1339.5, help="Estimated Eulerian tour length (km).")
    parser.add_argument("--uncertainty-km", type=float, default=46.024, help="Tour length uncertainty (km).")
    args = parser.parse_args()

    req_speed, req_unc = required_average_speed(args.distance_km, args.uncertainty_km)
    mean_h, mad_h, enduro_v, enduro_dv = analyze_enduro_dataset()

    print("=== Chapter 5: 24-Hour Transport Feasibility Analysis ===")
    print(f"Target tour distance        : {args.distance_km:,.1f} ± {args.uncertainty_km:.1f} km")
    print(f"Minimum required 24h speed  : {req_speed:.2f} ± {req_unc:.2f} km/h\n")
    print(f"Enduro benchmark (170 km)   : {mean_h:.6f} ± {mad_h:.6f} h -> {enduro_v:.1f} ± {enduro_dv:.2f} km/h\n")
    print(f"{'Transport Mode':38s} | {'Avg Speed':14s} | {'24h Distance':12s} | {'Feasible?'}")
    print("-" * 82)
    for ev in evaluate_transport_modes(args.distance_km, args.uncertainty_km):
        sp = f"{ev.avg_speed_kmh:.2f}" + (f" ± {ev.speed_uncertainty_kmh:.2f}" if ev.speed_uncertainty_kmh else "")
        print(f"{ev.mode:38s} | {sp + ' km/h':14s} | {ev.max_distance_24h_km:9.1f} km | {'YES' if ev.feasible else 'NO'}")


if __name__ == "__main__":
    main()
