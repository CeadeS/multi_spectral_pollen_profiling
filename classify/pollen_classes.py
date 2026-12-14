"""Class indices shared by all models, metadata files and evaluation scripts."""

CLASS_TO_INDEX = {
    "Brassica": 0,
    "Castanea": 1,
    "Centaurea": 2,
    "Helianthus": 3,
    "Phacelia": 4,
    "Rosaceae": 5,
    "Tilia": 6,
    "beads": 7,
    "no pollen": 8,
}

INDEX_TO_CLASS = {v: k for k, v in CLASS_TO_INDEX.items()}

# Classes that are not pollen types; usually left out when scoring pollen identification.
NON_TARGET_CLASSES = ("beads", "no pollen")
