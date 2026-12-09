from dataclasses import dataclass


@dataclass(frozen=True)
class LandCoverClass:
    code: int
    name: str
    group: str


# The NLCD legend for the conterminous US, which Annual NLCD shares.
CLASSES = {
    c.code: c
    for c in (
        LandCoverClass(11, "Open Water", "Water"),
        LandCoverClass(12, "Perennial Ice/Snow", "Water"),
        LandCoverClass(21, "Developed, Open Space", "Developed"),
        LandCoverClass(22, "Developed, Low Intensity", "Developed"),
        LandCoverClass(23, "Developed, Medium Intensity", "Developed"),
        LandCoverClass(24, "Developed, High Intensity", "Developed"),
        LandCoverClass(31, "Barren Land", "Barren"),
        LandCoverClass(41, "Deciduous Forest", "Forest"),
        LandCoverClass(42, "Evergreen Forest", "Forest"),
        LandCoverClass(43, "Mixed Forest", "Forest"),
        LandCoverClass(52, "Shrub/Scrub", "Shrubland"),
        LandCoverClass(71, "Grassland/Herbaceous", "Herbaceous"),
        LandCoverClass(81, "Pasture/Hay", "Planted/Cultivated"),
        LandCoverClass(82, "Cultivated Crops", "Planted/Cultivated"),
        LandCoverClass(90, "Woody Wetlands", "Wetlands"),
        LandCoverClass(95, "Emergent Herbaceous Wetlands", "Wetlands"),
    )
}
