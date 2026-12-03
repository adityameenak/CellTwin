"""Adapters converting public battery datasets into :class:`celltwin.data.CyclingData`.

Raw data files are never redistributed with CellTwin; each adapter documents where to
obtain its dataset, and the dataset's terms and citation.
"""

from celltwin.data.adapters.mcmaster import (
    LG_HG2_CITATION,
    LG_HG2_DATASET_URL,
    LG_HG2_LICENSE,
    LG_HG2_NOMINAL_CAPACITY_AH,
    find_test,
    list_tests,
    load_mcmaster_test,
    parse_test_filename,
)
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
from celltwin.data.adapters.stanford import (
    STANFORD_M50T_CITATION,
    STANFORD_M50T_DATASET_URL,
    STANFORD_M50T_LICENSE,
    STANFORD_M50T_NOMINAL_CAPACITY_AH,
    load_stanford_test,
)

__all__ = [
    "LG_HG2_CITATION",
    "LG_HG2_DATASET_URL",
    "LG_HG2_LICENSE",
    "LG_HG2_NOMINAL_CAPACITY_AH",
    "NASA_CAPACITY_CUTOFF_V",
    "NASA_CITATION",
    "NASA_COLUMN_MAPPING",
    "NASA_DOWNLOAD_URL",
    "NASA_RATED_CAPACITY_AH",
    "NASA_REPOSITORY_URL",
    "STANFORD_M50T_CITATION",
    "STANFORD_M50T_DATASET_URL",
    "STANFORD_M50T_LICENSE",
    "STANFORD_M50T_NOMINAL_CAPACITY_AH",
    "NASABatteryRecord",
    "NASAOperation",
    "find_test",
    "list_tests",
    "load_mcmaster_test",
    "load_nasa_battery",
    "load_stanford_test",
    "matlab_datevec_to_datetime",
    "parse_test_filename",
]
