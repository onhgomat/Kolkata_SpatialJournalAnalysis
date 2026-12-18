#!/usr/bin/env python3
"""OPTIONAL upstream replication template (not the original extraction code).
Requires original vector data and exact grid, CRS, tag/filter rules, and snapshot.
Requires geopandas and shapely >= 2. This script's example scales and tagging
rules are proposed for a NEW sensitivity analysis, not asserted for the CSV.
The primary analysis uses supplied CSV values; this template was syntax-checked
but not run on geospatial source data (which were not supplied).
"""
import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
from shapely import make_valid

MAJOR={"trunk","primary","secondary","trunk_link","primary_link","secondary_link"}
MINOR={"tertiary","tertiary_link","residential","service","unclassified","living_street","road"}
# This explicit policy excludes paths, cycleways, pedestrianways and motorway
# classes unless the researcher adds them and documents the change.

def fit_dimension(g, cell, scales, measure):
    """Positive-length (line) or positive-area (polygon) occupancy, fixed SW anchor.
    Partial edge boxes are clipped to the cell. Touch-only intersections excluded.
    Slope of log N against log(1/scale), R². Not an asymptotic dimension proof.
    """
    if g.is_empty:
        return np.nan,np.nan,[0]*len(scales)
    xmin,ymin,xmax,ymax=cell.bounds
    counts=[]
    for s in scales:
        count=0
        for i in range(math.ceil((xmax-xmin)/s)):
            for j in range(math.ceil((ymax-ymin)/s)):
                b=box(xmin+i*s,ymin+j*s,min(xmin+(i+1)*s,xmax),min(ymin+(j+1)*s,ymax)).intersection(cell)
                if g.intersects(b):
                    q=g.intersection(b)
                    if getattr(q,measure)>0:count+=1
        counts.append(count)
    ok=np.array(counts)>0
    if ok.sum()<3:return np.nan,np.nan,counts
    x=np.log(1/np.array(scales,float)[ok]);y=np.log(np.array(counts)[ok])
    slope,intercept=np.polyfit(x,y,1);pred=slope*x+intercept
    denom=((y-y.mean())**2).sum()
    r2=1-((y-pred)**2).sum()/denom if denom>0 else np.nan
    return slope,r2,counts

def clipped_union(gdf,cell,measure):
    idx=gdf.sindex.query(cell,predicate="intersects")
    parts=[]
    for g in gdf.geometry.iloc[idx]:
        q=g.intersection(cell)
        if getattr(q,measure)>0:parts.append(q)
    return unary_union(parts),len(parts)

def main():
    p=argparse.ArgumentParser()
    for f in ["roads","buildings","grid","out"]:p.add_argument("--"+f,required=True)
    p.add_argument("--crs",default="EPSG:32645",help="Verify projection against original grid.")
    p.add_argument("--highway-field",default="highway")
    p.add_argument("--scales",nargs="+",type=float,default=[5,10,20,40,80,160])
    a=p.parse_args();scales=sorted(set(a.scales))
    if len(scales)<3 or min(scales)<=0 or max(scales)>500:raise ValueError("Choose >=3 distinct positive scales <=500 m")
    def load(path):
        g=gpd.read_file(path)
        if g.crs is None:raise ValueError(f"Missing CRS in {path}")
        g=g.to_crs(a.crs);g.geometry=g.geometry.map(make_valid);return g
    grid=load(a.grid);roads=load(a.roads);buildings=load(a.buildings)
    if not grid.crs.is_projected or any(abs(x.unit_conversion_factor-1)>1e-8 for x in grid.crs.axis_info[:2]):
        raise ValueError("Grid CRS must be projected in metres.")
    if not {"grid_id","row","col"}.issubset(grid.columns):raise ValueError("Supply actual grid vector with grid_id, row, col.")
    if not grid.grid_id.is_unique:raise ValueError("Duplicate grid IDs")
    if not np.allclose(grid.area,250000,rtol=.001):raise ValueError("Expected full 500 m square cells; adjust for other scales.")
    if a.highway_field not in roads:raise ValueError("Missing highway tag field")
    roads=roads[roads.geom_type.isin(["LineString","MultiLineString"])].copy()
    buildings=buildings[buildings.geom_type.isin(["Polygon","MultiPolygon"])].copy()
    tag=roads[a.highway_field].astype(str)
    major=roads[tag.isin(MAJOR)];minor=roads[tag.isin(MINOR)]
    allroads=roads[tag.isin(MAJOR|MINOR)]
    result=[];counts=[]
    for r in grid.itertuples():
        cell=r.geometry
        g,n=clipped_union(allroads,cell,"length")
        gmajor,_=clipped_union(major,cell,"length")
        gminor,_=clipped_union(minor,cell,"length")
        gb,nb=clipped_union(buildings,cell,"area")
        dims={}
        for name,geom,measure in [("RFD",g,"length"),("RFD_thick",gmajor,"length"),("RFD_thin",gminor,"length"),("BFD",gb,"area")]:
            D,R2,N=fit_dimension(geom,cell,scales,measure)
            dims[name]=D;dims[name+"_R2"]=R2
            for s,count in zip(scales,N):
                counts.append(dict(grid_id=r.grid_id,layer=name,epsilon_m=s,occupied_boxes=count))
        centroid=gpd.GeoSeries([cell.centroid],crs=grid.crs).to_crs(4326).iloc[0]
        # For boundary-coincident line segments, both cells may count the segment:
        # disclose this convention or implement unique ownership before final analysis.
        result.append(dict(grid_id=r.grid_id,row=r.row,col=r.col,lat=centroid.y,long=centroid.x,
            coverage=1.,road_length_m=g.length,thick_length_m=gmajor.length,
            thin_length_m=gminor.length,thick_share=gmajor.length/g.length if g.length else np.nan,
            n_road_segments=n,n_buildings=nb,built_fraction=gb.area/cell.area,
            low_data_road=g.length<1000,low_data_built=nb<20,**dims))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(result).to_csv(out/"reconstructed_metrics.csv",index=False)
    pd.DataFrame(counts).to_csv(out/"occupied_box_counts.csv",index=False)
    print("Proposed vector recomputation complete. Check duplicates, boundary ownership, and class policy.")
if __name__=="__main__":main()
