cat > src/data_generator.py << 'EOF'
import numpy as np
import pandas as pd

SEVERITY_LABELS = ["None", "Low", "Medium", "High"]
LITHOLOGY = {0: "Sandstone", 1: "Shale", 2: "Granite", 3: "Limestone", 4: "Volcanic tuff"}
LITHO_SUSCEPTIBILITY = np.array([0.6, 1.0, 0.4, 0.7, 0.9])


def _smooth_field(lat, lon, rng, n_waves=6):
    """Spatially correlated hazard-zone signal built from random sinusoids."""
    field = np.zeros_like(lat)
    for _ in range(n_waves):
        kx, ky = rng.uniform(0.5, 4.0, size=2)
        phase = rng.uniform(0, 2 * np.pi)
        field += np.sin(kx * lat * np.pi + ky * lon * np.pi + phase)
    return field / n_waves


def generate_landslide_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)

    # Location (synthetic study area)
    lat = rng.uniform(9.0, 9.6, n)
    lon = rng.uniform(38.5, 39.5, n)

    # Terrain
    elevation = rng.gamma(shape=4.0, scale=350.0, size=n) + 200
    slope = np.clip(rng.gamma(shape=3.0, scale=6.0, size=n), 0, 70)
    lithology = rng.choice(len(LITHOLOGY), size=n, p=[0.25, 0.25, 0.15, 0.20, 0.15])
    dist_fault = rng.exponential(8.0, n)

    # Weather and surface conditions
    rain_30d = rng.gamma(shape=2.0, scale=60.0, size=n)
    rain_3d = rain_30d * rng.uniform(0.05, 0.35, n) + rng.gamma(1.2, 8.0, n)
    soil_moisture = np.clip(0.20 + 0.0035 * rain_30d + rng.normal(0, 0.04, n), 0.05, 0.60)
    ndvi = np.clip(rng.beta(5, 2, n) - 0.005 * np.maximum(slope - 35, 0), -0.1, 0.9)

    # Hidden spatial hazard factor (not given to the model, so it acts as unexplained variation)
    zone = _smooth_field(lat, lon, rng)

    # Latent risk: nonlinear thresholds plus noise
    risk = (
        0.08 * np.clip(slope - 15, 0, None)
        + 0.02 * np.clip(rain_3d - 20, 0, None)
        + 0.01 * np.clip(rain_30d - 80, 0, None)
        + 6.0 * (soil_moisture - 0.30)
        - 2.0 * (ndvi - 0.40)
        + 1.2 * (LITHO_SUSCEPTIBILITY[lithology] - 0.7)
        + 1.0 * np.exp(-dist_fault / 3.0)
        + 0.8 * zone
        + rng.normal(0, 0.6, n)
    )

    # Convert risk into four severity classes (~60% / 25% / 10% / 5%)
    cuts = np.quantile(risk, [0.60, 0.85, 0.95])
    severity = np.digitize(risk, cuts)

    return pd.DataFrame({
        "lat": lat,
        "lon": lon,
        "elevation_m": elevation.round(1),
        "slope_deg": slope.round(2),
        "rain_3d_mm": rain_3d.round(1),
        "rain_30d_mm": rain_30d.round(1),
        "soil_moisture": soil_moisture.round(3),
        "ndvi": ndvi.round(3),
        "dist_fault_km": dist_fault.round(2),
        "lithology": lithology,
        "severity": severity,
    })
EOF