import string
from typing import Any

import cv2 as cv
import rasterio
import numpy as np
import pandas as pd

class J2Metadata:
    """
    Stores metadata about the JP2 image, such as pixel size and top-left coordinates
    """

    pixelWidthMeters: float
    """Pixel width in meters"""

    tl_x: float
    """top left x coordinate in the original image"""
    tl_y: float
    """top left y coordinate in the original image"""

    date_raw: str
    """raw recording date from the CSV metadata"""

    image_flight_number: str
    """image flight number from the CSV metadata"""

    camera_sensor: str
    """camera sensor name"""

    leaf_index: int
    """German 'Belaubungszustand', indicator for how much leaves are on the ground(?)"""

class JP2Image:
    """
    JP2 Image class
    Loads full image data and allows normalization and color-mapping of infrared part
    """

    filename: str

    metadata: J2Metadata

    rawImage: np.ndarray
    rawRGBImage: np.ndarray
    rawIRImage: np.ndarray

    def __init__(self, filename):
        self.filename = filename
        self.metadata = J2Metadata()

    def load(self):
        """
        Loads the raw JP2 image and splits it into RGB and infrared parts
        :return: sets class variables
        """
        with rasterio.open(self.filename) as src:
            self.rawImage = src.read()

        self.rawRGBImage = self.rawImage[:3].transpose(1, 2, 0)
        self.rawIRImage = self.rawImage[3]

    def normalizedRGB(self) -> np.ndarray:
        """
        Normalizes RGB image to [0, 255]
        :return: normalized RGB OpenCV image
        """
        return cv.normalize(self.rawRGBImage, None, 0, 255, cv.NORM_MINMAX).astype('uint8')

    def normalizedIR(self) -> np.ndarray:
        """
        Normalizes IR image to [0, 255]
        :return: normalized Grayscale OpenCV image
        """
        ir = self.rawIRImage
        c_min, c_max = np.percentile(ir, (2, 98))
        ir = np.clip(ir, c_min, c_max)
        ir_norm = ((ir - c_min) / (c_max - c_min) * 255).astype(np.uint8)
        return ir_norm

    def colormappedIR(self, colormap: int = cv.COLORMAP_JET) -> np.ndarray:
        """
        Applies a colormap to the IR image part
        :return: normalized and colormapped IR OpenCV image
        """
        ir_norm = self.normalizedIR()
        ir_color = cv.applyColorMap(ir_norm, colormap)
        return ir_color

    def loadMetadataFromCSV(self, csvFile: str):
        """
        Loads metadata from CSV file
        :param csvFile: path to CSV file
        :return: sets class variables
        """
        entries = pd.read_csv(csvFile, skiprows=5, delimiter=';')
        entry = entries[entries['Kachelname'] == self.filename.split('/')[-1].split('.')[0]].iloc[0]
        self.loadMetadataFromToupleLine(entry)

    def loadMetadataFromToupleLine(self, entry: Any):
        """
        Loads metadata from a single line of the CSV file
        :param csvLine: a line from the CSV file
        :return: sets class variables
        """
        self.metadata.date_raw = entry['Aktualitaet']
        self.metadata.image_flight_number = entry['Bildflugnummer']
        self.metadata.camera_sensor = entry['Kamera_Sensor']
        ### a lot of metadata has been left out
        self.metadata.leaf_index = entry['Belaubungszustand']

    def loadMetadataFromJ2W(self, j2WFile: str):
        """
        Loads metadata from J2W file
        :param j2WFile: path to J2W file
        :return: sets class variables
        """
        with open(j2WFile, 'r') as j2W:
            lines = j2W.readlines()
        self.metadata.pixelWidthMeters = float(lines[0])
        # line 1 is rotation
        # line 2 is rotation
        # line 3 is pixel height (irrelevant here since the pixels are square)
        self.metadata.tl_x = float(lines[4])
        self.metadata.tl_y = float(lines[5])


if __name__ == "__main__":
    jp2 = JP2Image('./testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2')
    jp2.load()
    jp2.loadMetadataFromJ2W('./testdata/dop10rgbi_32_342_5676_1_nw_2025.j2w')
    jp2.loadMetadataFromCSV('./testdata/dop_nw.csv')
    cv.imshow("RGB", jp2.normalizedRGB())
    cv.imshow("Infrared", jp2.normalizedIR())
    cv.imshow("Infrared Color", jp2.colormappedIR())
    cv.waitKey(0)