"""Where a passage is about: Arizona, the rest of the Southwest, elsewhere, or unsaid.

Source queries select documents that mention Arizona somewhere, which lets in
multi-state and national documents (a nationwide broadband EIS, migratory bird
hunting zones in Kansas). This stage tags each passage and document with the
places they name, so Part B can keep the regional text without dropping whole
documents that only partly concern Arizona (e.g. a six-state solar PEIS).

Matching is case-sensitive on proper names. City names shared with other states
(Glendale, Peoria, Mesa, ...) are left out on purpose.

Rule for `in_region` (a passage is about the study region):
  - it names an Arizona or other Southwest place, or
  - it names no place at all, and either its document's region share (region
    mentions / all place mentions) is >= DOC_REGION_SHARE, or the document names
    no place at all (every source query is already regional), or the source is
    published in Arizona (LOCAL_SOURCES: a local paper's unplaced story is local,
    even when wire stories about elsewhere lower the page's share).
Passages naming only places outside the Southwest are out of region.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

ARIZONA = [
    "Arizona", "Ariz.",
    # counties
    "Apache County", "Cochise County", "Coconino County", "Gila County", "Graham County",
    "Greenlee County", "La Paz County", "Maricopa County", "Mohave County", "Navajo County",
    "Pima County", "Pinal County", "Santa Cruz County", "Yavapai County", "Yuma County",
    # cities and towns not shared with other states
    "Phoenix", "Tucson", "Scottsdale", "Tempe", "Flagstaff", "Prescott", "Yuma", "Buckeye",
    "Goodyear", "Casa Grande", "Lake Havasu", "Sierra Vista", "Kingman", "Nogales",
    "Bullhead City", "Apache Junction", "Queen Creek", "Sedona", "Payson", "Show Low",
    "Wickenburg", "Florence", "Safford", "Douglas, AZ", "Bisbee", "Holbrook", "Winslow",
    "Page, AZ", "Tuba City", "Marana", "Oro Valley", "Sahuarita", "Green Valley",
    "Fountain Hills", "Cave Creek", "Ajo", "Gila Bend", "Parker, AZ", "Quartzsite",
    # features, agencies and lands
    "Salt River", "Gila River", "Verde River", "San Pedro River", "Santa Cruz River",
    "Agua Fria", "Little Colorado River", "Bill Williams River", "Mogollon Rim",
    "Grand Canyon", "Tonto National Forest", "Coconino National Forest",
    "Kaibab National Forest", "Prescott National Forest", "Coronado National Forest",
    "Apache-Sitgreaves", "Organ Pipe", "Saguaro National Park", "Petrified Forest",
    "Central Arizona Project", "Salt River Project", "Phoenix AMA", "Tucson AMA",
    "Pinal AMA", "Prescott AMA", "Santa Cruz AMA", "ADWR", "ADOT", "ADEQ",
    "Tohono O'odham", "Tohono O’odham", "Hopi", "San Carlos Apache", "White Mountain Apache",
    "Fort Apache", "Navajo Nation", "Hualapai", "Havasupai", "Yavapai-Apache",
    "Pascua Yaqui", "Cocopah", "Colorado River Indian Tribes", "Fort Mojave",
    "Ak-Chin", "Gila River Indian Community", "Salt River Pima",
]

SOUTHWEST = [
    "New Mexico", "Nevada", "Utah", "California", "Colorado", "Texas", "Sonora",
    "Baja California", "Chihuahua",
    "Las Vegas", "Albuquerque", "Santa Fe", "Las Cruces", "El Paso", "Los Angeles",
    "San Diego", "Imperial Valley", "Salt Lake City", "St. George", "Reno", "Hermosillo",
    "Mojave Desert", "Sonoran Desert", "Chihuahuan Desert", "Great Basin",
    "Colorado Plateau", "Colorado River", "Lake Mead", "Lake Powell", "Rio Grande",
    "Four Corners",
]

OTHER = [
    "Alabama", "Alaska", "Arkansas", "Connecticut", "Delaware", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
    "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "New Hampshire", "New Jersey", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Vermont", "Virginia",
    "West Virginia", "Washington State", "Wisconsin", "Wyoming", "Puerto Rico",
    "Chesapeake", "Great Lakes", "Appalachia", "Gulf of Mexico", "Pacific Northwest",
]

DOC_REGION_SHARE = 0.5
LOCAL_SOURCES = {"chronam", "legiscan", "cronkite_news", "az_luminaria", "az_mirror"}

_KIND = {**{p: "other" for p in OTHER}, **{p: "southwest" for p in SOUTHWEST}, **{p: "arizona" for p in ARIZONA}}
# Longest names first so "Colorado River Indian Tribes" wins over "Colorado River" and
# "Colorado"; "West Virginia" over "Virginia"; "New Mexico" is not "Mexico".
_PATTERN = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(p) for p in sorted(_KIND, key=len, reverse=True)) + r")(?![\w-])"
)


@dataclass
class Places:
    arizona: int = 0
    southwest: int = 0
    other: int = 0

    @property
    def total(self) -> int:
        return self.arizona + self.southwest + self.other

    @property
    def region_share(self) -> float | None:
        return (self.arizona + self.southwest) / self.total if self.total else None

    @property
    def label(self) -> str:
        if self.arizona:
            return "arizona"
        if self.southwest:
            return "southwest"
        if self.other:
            return "other"
        return "none"

    def __iadd__(self, other: "Places") -> "Places":
        self.arizona += other.arizona
        self.southwest += other.southwest
        self.other += other.other
        return self


def places(text: str) -> Places:
    kinds = Counter(_KIND[m] for m in _PATTERN.findall(text))
    return Places(kinds["arizona"], kinds["southwest"], kinds["other"])


def in_region(passage: Places, doc_region_share: float | None, local: bool = False) -> bool:
    if passage.arizona or passage.southwest:
        return True
    if passage.other:
        return False
    return local or doc_region_share is None or doc_region_share >= DOC_REGION_SHARE
