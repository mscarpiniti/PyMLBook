# -*- coding: utf-8 -*-
"""
This script shows the basic functionalities of the GeoPandas library.

Created on Tue April  28 11:02:44 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# GeoPandas is an extension of Pandas designed for working with geospatial data.

# A GeoDataFrame can be created from existing data as:
import geopandas as gpd
from shapely.geometry import Point

data = {'city': ['Rome', 'Paris', 'Berlin'], 'lon': [12.5, 2.35, 13.4], 'lat': [41.9, 48.85, 52.52]}

df = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data['lon'], data['lat']), crs="EPSG:4326")

# GeoPandas supports common geospatial file formats such as Shapefile and GeoJSON:

gdf = gpd.read_file("../data/maps/countries.shp")
# gdf.to_file("output.geojson", driver="GeoJSON")

# GeoPandas enables spatial operations directly on geometries:
italy = gdf[gdf['COUNTRY'] == 'Italy']

gdf['area'] = gdf.geometry.area
gdf['centroid'] = gdf.geometry.centroid


# It is possible also to make coordinate transformations:
gdf = gdf.to_crs(epsg=3857)

# GeoPandas supports spatial joins:
regions = gpd.read_file("../data/maps/regions.shp")
cities = gpd.read_file("../data/maps/cities.shp")

joined = gpd.sjoin(regions, cities, predicate="covers")

# Overlay operations allow combining geometries:
# intersection = gpd.overlay(gdf1, gdf2, how="intersection")
# difference = gpd.overlay(gdf1, gdf2, how="difference")


# %% Plotting

# GeoPandas integrates with Matplotlib for quick plotting:
# Add population information to regions
population = [122532,4251868,1510143,10033918,1086252,4853472,1193284,3657716,851473,5709178,1269118,3877395,5582337,287814,530004,1834646,4787390,1562381,4461998,1480545]
regions['population'] = population

regions.plot(column='population', cmap='Reds', legend=True)


# Multiple layers can be also combined:
ax1 = italy.plot()
ax2 = regions.plot(color='lightgray')
cities.plot(ax=ax2, color='red', markersize=10)


# As a further example, we can compute distances between cities:
rome = df.loc[df['city'] == 'Rome'].geometry.iloc[0]
df['distance_to_rome'] = df.distance(rome)


# If we need a data projection:
df_proj = df.to_crs(epsg=3857)
rome = df_proj.loc[df_proj['city'] == 'Rome'].geometry.iloc[0]
df_proj['distance_to_rome'] = df_proj.distance(rome)
