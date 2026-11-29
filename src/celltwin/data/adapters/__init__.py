"""Adapters converting public battery datasets into :class:`celltwin.data.CyclingData`.

Raw data files are never redistributed with CellTwin; each adapter documents where to
obtain its dataset, and the dataset's terms and citation.
"""

from celltwin.data.adapters.nasa import (
    NASA_CAPACITY_CUTOFF_V,
    NASA_CITATION,
    NASA_COLUMN_MAPPING,
    NASA_DOWNLOAD_URL,
    NASA_RATED_CAPACITY_AH,
    NASA_REPOSITORY_URL,
    NASABatteryRecord,
    NASAOperation,
    load_nasa_battery,
    matlab_datevec_to_datetime,
)

__all__ = [
    "NASA_CAPACITY_CUTOFF_V",
    "NASA_CITATION",
    "NASA_COLUMN_MAPPING",
    "NASA_DOWNLOAD_URL",
    "NASA_RATED_CAPACITY_AH",
    "NASA_REPOSITORY_URL",
    "NASABatteryRecord",
    "NASAOperation",
    "load_nasa_battery",
    "matlab_datevec_to_datetime",
]
