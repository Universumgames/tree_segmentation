from flask import Flask, render_template, request, jsonify, Response
import pandas as pd
from pyproj import Transformer

from tile_processor.config import PipelinePaths, ProcessingConfig
from tile_processor.models import RenderMode
from tile_processor.pipeline import run_pipeline

app = Flask(__name__)

# WGS84 -> ETRS89 / UTM32N

to_utm = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:25832",
    always_xy=True
)

to_wgs = Transformer.from_crs(
    "EPSG:25832",
    "EPSG:4326",
    always_xy=True
)

df = pd.read_csv(
    PipelinePaths().dop_metadata_csv,
    sep=";",
    decimal=",",
    skiprows=5
)

tiles = []

for _, row in df.iterrows():
    try:
        pixel_size = float(row["Bodenpixelgroesse"]) / 100.0
        cols = int(row["Anzahl_Spalten"])
        rows = int(row["Anzahl_Zeilen"])

        xmin = float(row["Koordinatenursprung_East"])
        ymin = float(row["Koordinatenursprung_North"])

        width = cols * pixel_size
        height = rows * pixel_size

        xmax = xmin + width
        ymax = ymin + height

        tiles.append({
            "name": row["Kachelname"],
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax
        })

    except Exception:
        pass


def intersects(a, b):
    return not (
        a["xmax"] < b["xmin"] or
        a["xmin"] > b["xmax"] or
        a["ymax"] < b["ymin"] or
        a["ymin"] > b["ymax"]
    )


@app.route("/")
def index():
    return render_template("index.html")

def convert_bbox(xmin, ymin, xmax, ymax):
    west, south = to_wgs.transform(xmin, ymin)
    east, north = to_wgs.transform(xmax, ymax)
    return west, south, east, north


@app.route("/search", methods=["POST"])
def search():

    data = request.json

    west = data["west"]
    south = data["south"]
    east = data["east"]
    north = data["north"]

    xmin, ymin = to_utm.transform(west, south)
    xmax, ymax = to_utm.transform(east, north)

    selection = {
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax
    }

    result = []

    for tile in tiles:
        if intersects(tile, selection):
            print(tile)
            westT, southT, eastT, northT = convert_bbox(tile["xmin"], tile["ymin"], tile["xmax"], tile["ymax"])

            result.append({
                "name": tile["name"],
                "west": westT,
                "east": eastT,
                "south": southT,
                "north": northT
            })

    return jsonify(result)

global_xmin = min(t["xmin"] for t in tiles)
global_xmax = max(t["xmax"] for t in tiles)
global_ymin = min(t["ymin"] for t in tiles)
global_ymax = max(t["ymax"] for t in tiles)

@app.route("/bounds")
def bounds():

    west, south = to_wgs.transform(
        global_xmin,
        global_ymin
    )

    east, north = to_wgs.transform(
        global_xmax,
        global_ymax
    )

    return jsonify({
        "west": west,
        "south": south,
        "east": east,
        "north": north
    })

@app.route("/download", methods=["POST"])
def download():
    tile_ids = request.json["tile_ids"]
    run_pipeline(
        mode=RenderMode.DL_ONLY,
        limit=100,
        city=None,
        tile_ids=tile_ids,
        paths=PipelinePaths(),
        config=None,
    )
    return Response(status=200)

if __name__ == "__main__":
    app.run(debug=True)