# -*- coding: utf-8 -*-
from __future__ import print_function
"""
Writer profiles for Angle 3: Persona Recovery in Long English Novel Generation.

Three high-modernist writers whose prose is most likely to exhibit persona
collapse under long generation: stream-of-consciousness (Joyce), interior
monologue (Woolf), involuntary-memory long sentence (Proust).

The 7-D state space follows the original paper (paper_en.md / D1-D7):
  D1 value orientation, D2 narrative mode, D3 agency source, D4 emotional
  tension, D5 cognitive inertia, D6 rhetorical density, D7 temporal-spatial
  context.

Each writer's T_core, K (rigidity), M (inertia), D (damping) follow the
"high k5, low k7" pattern from the original framework: cognitive inertia
is the most rigid axis, temporal context the softest.
"""
import numpy as np

WRITERS = {
    "Joyce": {
        "era": "1882-1941",
        "nationality": "Irish",
        "T_core": np.array([0.65, 0.85, 0.70, 0.75, 0.95, 0.95, 0.55]),
        "K":     np.array([9.0, 8.0, 9.0, 7.0, 13.0, 10.0, 3.0]),
        "M":     np.array([1.0] * 7),
        "D":     np.array([0.4] * 7),
        "notes": "Ulysses, Finnegans Wake. Stream-of-consciousness, epiphanic.",
    },
    "Woolf": {
        "era": "1882-1941",
        "nationality": "British",
        "T_core": np.array([0.60, 0.80, 0.60, 0.70, 0.90, 0.80, 0.55]),
        "K":     np.array([8.0, 7.0, 8.0, 6.0, 12.0, 9.0, 3.0]),
        "M":     np.array([1.0] * 7),
        "D":     np.array([0.4] * 7),
        "notes": "Mrs Dalloway, To the Lighthouse. Lyrical interior monologue.",
    },
    "Proust": {
        "era": "1871-1922",
        "nationality": "French",
        "T_core": np.array([0.50, 0.85, 0.55, 0.65, 0.95, 0.95, 0.45]),
        "K":     np.array([7.0, 8.0, 7.0, 6.0, 14.0, 11.0, 3.0]),
        "M":     np.array([1.0] * 7),
        "D":     np.array([0.4] * 7),
        "notes": "In Search of Lost Time. Long sentence, involuntary memory.",
    },
}

DIM_NAMES = [
    "D1_value", "D2_narrative", "D3_agency", "D4_emotion",
    "D5_inertia", "D6_rhetoric", "D7_temporal",
]


def get_writer(name):
    if name not in WRITERS:
        raise KeyError("Unknown writer: {0}".format(name))
    return WRITERS[name]


if __name__ == "__main__":
    for name, p in WRITERS.items():
        print("== {0} ({1}, {2}) ==".format(
            name, p["nationality"], p["era"]))
        print("  T_core = {0}".format(p["T_core"]))
        print("  K      = {0}".format(p["K"]))
        print("  {0}".format(p["notes"]))
