from pyproj import Transformer

_transformer_25832_4326 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
_transformer_4326_25832 = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)

def transformCoordinateFromGermanToGeographic(x: float,y: float) -> tuple[float, float]:
    """
    Converts coordinates from german coordinate system (EPSG:25832) to geographic coordinates (EPSG:4326)
    :param x: x coordinate
    :param y: y coordinate
    :return: transformed coordinate
    """
    return _transformer_25832_4326.transform(x, y)

def transformCoordinateFromGeographicToGerman(x: float, y: float) -> tuple[float, float]:
    """
    Converts coordinates from geographic coordinates (EPSG:4326) to german coordinate system (EPSG:25832)
    :param x: x coordinate
    :param y: y coordinate
    :return: transformed coordinate
    """
    return _transformer_4326_25832.transform(x, y)

def transformHeightFromGermanToHNN(z: float) -> float:
    """
    Converts height from german height system (EPSG:7837) to "height above normal null"
    :param z: height in german height system
    :return: transformed height
    """
    return -1