const map = L.map('map').setView([51.5, 8.6], 10);

let coverageRect = null;

function colorFromString(str) {
    let hash = 0;
    for (let i = 0; i < str.length; i++) {
        hash = str.charCodeAt(i) + ((hash << 5) - hash);
    }

    let color = "#";
    for (let i = 0; i < 3; i++) {
        const value = (hash >> (i * 8)) & 0xff;
        color += ("00" + value.toString(16)).slice(-2);
    }

    return color;
}

fetch("/bounds")
    .then(r => r.json())
    .then(bounds => {

        coverageRect = L.rectangle([
            [bounds.south, bounds.west],
            [bounds.north, bounds.east]
        ]);

        coverageRect.addTo(map);

        map.fitBounds(
            coverageRect.getBounds()
        );
    });

L.tileLayer(
    'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    {
        maxZoom: 19
    }
).addTo(map);

let tileLayer = L.layerGroup().addTo(map);

function renderTiles(tiles) {

    tileLayer.clearLayers();

    for (const tile of tiles) {

        const color = colorFromString(tile.name);

        const rect = L.rectangle(
            [
                [tile.south, tile.west],
                [tile.north, tile.east]
            ],
            {
                color: color,
                weight: 1,
                fillOpacity: 0.35
            }
        );

        rect.bindPopup(tile.name);

        rect.addTo(tileLayer);
    }
}

const drawnItems = new L.FeatureGroup();
map.addLayer(drawnItems);

const drawControl = new L.Control.Draw({
    draw: {
        polygon: false,
        polyline: false,
        circle: false,
        marker: false,
        circlemarker: false,
        rectangle: true
    },
    edit: {
        featureGroup: drawnItems
    }
});

map.addControl(drawControl);

let lastSelectedTileIDs = []

map.on(L.Draw.Event.CREATED, async function (event) {

    drawnItems.clearLayers();

    const layer = event.layer;
    drawnItems.addLayer(layer);

    const bounds = layer.getBounds();

    const payload = {
        west: bounds.getWest(),
        south: bounds.getSouth(),
        east: bounds.getEast(),
        north: bounds.getNorth()
    };

    const response = await fetch('/search', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
    });

    const tiles = await response.json();
    console.log(tiles)
    renderTiles(tiles);

    document.getElementById("output").value =
        tiles.map((t) => t.name).join("\n");

    lastSelectedTileIDs = tiles.map((t) => {
        let name = `${t.name}`
        let firstIndex = name.indexOf("_")
        let lastIndex = name.lastIndexOf("_")
        let id = name.substring(firstIndex + 1, lastIndex)
        return `${id}`
    })

    document.getElementById("outputCMD").value =
        tiles.map((t) => {
            let name = `${t.name}`
            let firstIndex = name.indexOf("_")
            let lastIndex = name.lastIndexOf("_")
            let id = name.substring(firstIndex + 1, lastIndex)
            return `--tile-id ${id}`
        }).join("\n");
});

let followMe = false;
let watchId = null;

function startWatching() {
    watchId = navigator.geolocation.watchPosition((pos) => {
        const lat = pos.coords.latitude;
        const lon = pos.coords.longitude;

        map.setView([lat, lon], 18);
    });
}

function stopWatching() {
    navigator.geolocation.clearWatch(watchId);
    watchId = null;
}

document.getElementById("locate-btn").onclick = () => {

    followMe = !followMe;

    if (followMe) {
        startWatching();
    } else {
        stopWatching();
    }
};

document.getElementById("download").onclick = async () => {
    await fetch('/download', {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({tile_ids: lastSelectedTileIDs})
    })
}