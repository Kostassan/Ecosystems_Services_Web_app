from flask import Flask, render_template, request, jsonify
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
import csv
import pyproj
import pandas as pd
from flask_bootstrap import Bootstrap
import os
from werkzeug.utils import secure_filename
from pathlib import Path

app = Flask(__name__)
bootstrap = Bootstrap(app)

# Get the directory where the script is located
BASE_DIR = Path(__file__).resolve().parent

ASSETS_DIR = BASE_DIR / 'assets'
RASTER_FILE = ASSETS_DIR / 'EUNIS2.tif'
CSV_FILE = ASSETS_DIR / 'colormap.csv'
ES_SCORES_FILE = ASSETS_DIR / 'ES_Scores.csv'

uploaded_shapefile = None

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'zip'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def read_csv(file_path):
    color_dict = {}
    with open(file_path, mode='r') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            color_dict[int(row['hab'])] = {'color': row['color'], 'label': row['Habitat']}
    return color_dict

def read_es_scores(file_path):
    df = pd.read_csv(file_path)
    df['hab'] = df['hab'].astype(str)
    return df

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_shapefile', methods=['POST'])
def upload_shapefile():
    global uploaded_shapefile
    if 'shapefile' not in request.files:
        return jsonify({"status": "error", "message": "No file part"})
    
    file = request.files['shapefile']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        uploaded_shapefile = filepath
        return jsonify({"status": "success", "message": "Shapefile uploaded successfully"})
    
    return jsonify({"status": "error", "message": "Invalid file type"})

@app.route('/clip_raster', methods=['POST'])
def clip_raster():
    global uploaded_shapefile
    with rasterio.open(RASTER_FILE) as src:
        raster_crs = src.crs
    if uploaded_shapefile:
        # Process the uploaded shapefile
        gdf = gpd.read_file(uploaded_shapefile)
        if gdf.crs != raster_crs:
            gdf = gdf.to_crs(raster_crs)
        polygon = gdf.geometry.unary_union
        uploaded_shapefile = None  # Reset the uploaded shapefile
    else:
        # Process the drawn polygon
        data = request.json
        if not data.get('features') or len(data['features']) == 0:
            return jsonify({"status": "error", "message": "No polygon drawn or shapefile uploaded. Please draw a polygon or upload a shapefile first."})
        polygon = shape(data['features'][0]['geometry'])

    color_dict = read_csv(CSV_FILE)
    es_scores_df = read_es_scores(ES_SCORES_FILE)

    try:
        with rasterio.open(RASTER_FILE) as src:
            out_image, out_transform = mask(src, [polygon], crop=True)
            out_image = np.squeeze(out_image)
            if out_image.ndim == 3 and out_image.shape[0] == 1:
                out_image = out_image[0]
            
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "count": 1,
                "height": out_image.shape[0],
                "width": out_image.shape[1],
                "transform": out_transform
            })

            mask_image = out_image != src.nodata
            shapes_generator = shapes(out_image, mask=mask_image, transform=out_transform)

            polygons = []
            legend = {}
            geometries = []

            for geom, hab in shapes_generator:
                hab = int(hab)
                habitat_info = color_dict.get(hab, {"color": "#FFFFFF", "label": "Unknown"})
                polygon_feature = {
                    "type": "Feature",
                    "geometry": geom,
                    "properties": {
                        "color": habitat_info['color'],
                        "label": habitat_info['label']
                    }
                }
                polygons.append(polygon_feature)
                geometries.append((str(hab), shape(geom)))

                if habitat_info['label'] not in legend:
                    legend[habitat_info['label']] = habitat_info['color']

            gdf = gpd.GeoDataFrame(geometry=[geom for _, geom in geometries], crs=src.crs)
            gdf = gdf.to_crs(epsg=4326)

            geod = pyproj.Geod(ellps='WGS84')
            gdf['area_hectares'] = gdf.geometry.apply(lambda geom: abs(geod.geometry_area_perimeter(geom)[0]) / 10000)

            habitat_df = pd.DataFrame([(geom[0], gdf.loc[i, 'area_hectares']) for i, geom in enumerate(geometries)], columns=['hab', 'area'])
            habitat_df['hab'] = habitat_df['hab'].astype(str)
            habitat_df['area_doubled'] = round(habitat_df['area'] * 2, 2)
            
            merged_df = habitat_df.merge(es_scores_df, on='hab', how='left')

            polar_chart_data = {}
            for column in es_scores_df.columns:
                if column != 'hab':
                    polar_chart_data[column] = (merged_df['area_doubled'] * merged_df[column]).sum()

            area_summary = habitat_df.groupby('hab')['area'].sum().reset_index()
            area_summary['label'] = area_summary['hab'].map(lambda x: color_dict[int(x)]['label'])
            area_summary = area_summary[['label', 'area']].to_dict('records')
            area_summary = [{'label': item['label'], 'area': round(item['area'], 2)} for item in area_summary]

            print("Area Summary (hectares):", area_summary)
            print("Polar Chart Data:", polar_chart_data)

        return jsonify({
            "status": "success",
            "polygons": polygons,
            "legend": legend,
            "area_summary": area_summary,
            "polar_chart_data": polar_chart_data
        })
    except Exception as e:
        print("Error:", e)
        return jsonify({"status": "error", "message": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
