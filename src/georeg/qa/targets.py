"""The accuracy targets a mission may set: kept apart from :mod:`georeg.qa.grade` so the
coordinator can check a mission without loading the engine (NumPy, OpenCV, Numba)."""

#: The CE90 targets a mission may set, in metres (Lior, 12 Dec: 3, 5 or 10 m).
TARGET_RANGE_M = (3.0, 10.0)
