"""Display-only model selection from the detected CarParams fingerprint."""

# The K8 PE OBJ uses width, length and height normalization in that order.
K8_EGO_SCALE = (1.88, 5.05, 1.48)
K8_DRIVING_EGO_SCALE = tuple(dimension * 0.85 for dimension in K8_EGO_SCALE)

# Nominal visual footprints in metres (width, length, height). The HUD
# identifies a class; it does not report the measured size of the object.
SURROUND_OBJECT_SIZES = {
    "truck": (2.32, 6.59, 3.00),
    "person": (0.62, 0.59, 1.73),
    "bicycle": (0.61, 1.77, 1.59),
    "motorcycle": (0.81, 1.99, 1.51),
    "cone": (0.45, 0.45, 0.72),
}

# Explicit families avoid matching unrelated names (for example IONIQ 6).
EGO_MODEL_FINGERPRINTS = {
    "HYUNDAI_IONIQ_5": "ioniq5",
    "HYUNDAI_IONIQ_5_PE": "ioniq5",
    "HYUNDAI_IONIQ_5_N": "ioniq5",
    "HYUNDAI_STARIA_4TH_GEN": "staria",
    "HYUNDAI_STARIA_EV": "staria",
    "HYUNDAI_TUCSON_4TH_GEN": "tucson",
    "KIA_CARNIVAL_4TH_GEN": "carnival",
    "KIA_EV9": "ev9",
    "KIA_K8_HEV_PE": "k8",
    "KIA_SPORTAGE_5TH_GEN": "sportage",
}


def ego_model_name(car_fingerprint: str) -> str:
    return EGO_MODEL_FINGERPRINTS.get(car_fingerprint, "ev6")
