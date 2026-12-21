cat > src/model.py << 'EOF'
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.data_generator import generate_landslide_data, SEVERITY_LABELS

FEATURES = [
    "elevation_m", "slope_deg", "rain_3d_mm", "rain_30d_mm",
    "soil_moisture", "ndvi", "dist_fault_km", "lithology",
]
LITHO_IDX = FEATURES.index("lithology")


def train_model(n=5000, seed=42):
    df = generate_landslide_data(n=n, seed=seed)
    X, y = df[FEATURES], df["severity"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        class_weight="balanced",
        categorical_features=[LITHO_IDX],
        random_state=seed,
    )
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    metrics = {
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "report": classification_report(
            y_te, pred, labels=[0, 1, 2, 3], target_names=SEVERITY_LABELS,
            output_dict=True, zero_division=0,
        ),
        "confusion": confusion_matrix(y_te, pred, labels=[0, 1, 2, 3]),
    }
    return model, df, metrics
EOF