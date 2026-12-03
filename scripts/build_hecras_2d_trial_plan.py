"""Write the editable HEC-RAS 7 project for the VGTB October 2025 trial."""

import csv
from datetime import datetime
from itertools import islice
from pathlib import Path
import shutil

import geopandas as gpd

from prepare_hecras_trial_geometry import AREA, EVENT, OUTPUT, SPACING


PROJECT = "VGTB_202510_trial"
INPUTS = {
    "inflow.dss": EVENT / "trial_boundaries/trial_inflow_dams_muskingum_202510.dss",
    "stage_smoc.dss": EVENT / "trial_boundaries/trial_stage_smoc_reference_202510.dss",
    "rain_imerg.dss": EVENT / "imerg_late_v07_hourly_20251025_31_utm49n.dss",
}


def fixed_coordinates(points, count_per_line):
    coordinates = iter(points)
    return ["".join(f"{coordinate:16.6f}" for point in group for coordinate in point)
            for group in iter(lambda: list(islice(coordinates, count_per_line)), [])]


def write(suffix, data):
    (OUTPUT / f"{PROJECT}.{suffix}").write_text("\n".join(data) + "\n", encoding="ascii")


def geometry_data(domain, seeds, boundaries):
    centroid = domain.centroid.coords[0]
    outline = list(domain.exterior.coords)
    min_x, min_y, max_x, max_y = domain.bounds
    timestamp = datetime.now().strftime("%d%b%Y %H:%M:%S")
    data = ["Geom Title=VGTB coarse 2D trial", "Program Version=7.00",
            f"Viewing Rectangle={min_x},{max_x},{max_y},{min_y}", "",
            f"Storage Area={AREA:<16},{centroid[0]:.6f},{centroid[1]:.6f}",
            f"Storage Area Surface Line= {len(outline)}", *fixed_coordinates(outline, 1),
            "Storage Area Type= 0", "Storage Area Area=", "Storage Area Min Elev=", "Storage Area Is2D=-1",
            f"Storage Area Point Generation Data=,,{SPACING},{SPACING}",
            f"Storage Area 2D Points= {len(seeds)}", *fixed_coordinates(seeds, 2),
            f"Storage Area 2D PointsPerimeterTime={timestamp}", "Storage Area Mannings=0.045",
            "2D Cell Volume Filter Tolerance=0.01", "2D Cell Minimum Area Fraction=0.01",
            "2D Face Profile Filter Tolerance=0.01", "2D Face Area Elevation Profile Filter Tolerance=0.01",
            "2D Face Area Elevation Conveyance Ratio=0.02", "2D Face Area Laminar Depth=0.06", ""]
    for row in boundaries.itertuples(index=False):
        start, end = row.geometry.coords
        middle = row.geometry.interpolate(0.5, normalized=True).coords[0]
        data += [f"BC Line Name={row.name:<32}", f"BC Line Storage Area={AREA:<16}",
                 f"BC Line Start Position={start[0]:.6f},{start[1]:.6f}",
                 f"BC Line Middle Position={middle[0]:.6f},{middle[1]:.6f}",
                 f"BC Line End Position={end[0]:.6f},{end[1]:.6f}",
                 "BC Line Arc= 2", *fixed_coordinates([start, end], 2),
                 "BC Line Text Position=1.79769313486232E+308,1.79769313486232E+308", ""]
    return data + ["LCMann Table=0", "Chan Stop Cuts=-1", "Use User Specified Reach Order=0",
                   "GIS Ratio Cuts To Invert=-1", "GIS Limit At Bridges=0", "Composite Channel Slope=5"]


def flow_data(boundaries, rain_pathname):
    data = ["Flow Title=Routed dams and unadjusted SMOC for trial only", "Program Version=7.00", "Use Restart= 0"]
    for row in boundaries.itertuples(index=False):
        flow = row.kind == "flow"
        parameter, suffix, dss = (("FLOW", "TRIAL-DAMS-MUSKINGUM", "inflow.dss") if flow else
                                  ("STAGE", "SMOC-REFERENCE-GLOBAL-MSL", "stage_smoc.dss"))
        location = f"{'':16},{'':16},{'':8},{'':8},{'':16},{AREA:16},{'':16},{row.name:32},{'':32}"
        data += [f"Boundary Location={location}", "Interval=1HOUR",
                 f"{parameter.title()} Hydrograph= 0"]
        if flow:
            data += ["Stage Hydrograph TW Check=0", "Flow Hydrograph Slope= 0.001"]
        data += [f"DSS File=.\\DSS\\{dss}",
                 f"DSS Path=/VU GIA-THU BON/{row.name}/{parameter}/01Oct2025/1Hour/{suffix}/",
                 "Use DSS=True", "Use Fixed Start Time=False", "Fixed Start Date/Time=,",
                 "Is Critical Boundary=False", "Critical Boundary Flow="]
    return data + ["Met Point Raster Parameters=,,,,", "Precipitation Mode=Enable", "Wind Mode=No Wind Forces",
                   "Air Density Mode=", "Wave Mode=No Wave Forcing", "Met BC=Precipitation|Mode=Gridded",
                   "Met BC=Precipitation|Gridded Source=DSS", "Met BC=Precipitation|Constant Units=mm/hr",
                   r"Met BC=Precipitation|Gridded DSS Filename=.\DSS\rain_imerg.dss",
                   f"Met BC=Precipitation|Gridded DSS Pathname={rain_pathname}",
                   "Met BC=Evapotranspiration|Mode=None"]


def main():
    gpkg = OUTPUT / "trial_geometry.gpkg"
    domain = gpd.read_file(gpkg, layer="perimeter").geometry.iloc[0]
    points = gpd.read_file(gpkg, layer="mesh_seeds").geometry
    boundaries = gpd.read_file(gpkg, layer="boundary_lines")
    if list(boundaries["name"]) != ["VU GIA", "THU BON", "CUA HAN", "CUA DAI"]:
        raise ValueError("The four expected boundary lines are missing.")
    with (EVENT / "imerg_late_v07_hourly_20251025_31_utm49n_catalog.csv").open(newline="", encoding="utf-8") as file:
        first_rain = next(csv.DictReader(file))["pathname"]
    (OUTPUT / "DSS").mkdir(exist_ok=True)
    for name, source in INPUTS.items():
        shutil.copyfile(source, OUTPUT / "DSS" / name)

    write("prj", ["Proj Title=Vu Gia Thu Bon October 2025 software trial", "Current Plan=p01", "Current Geom=g01",
                  "Default Exp/Contr=0.3,0.1", "SI Units", "Geom File=g01", "Flow File=u01", "Plan File=p01",
                  "Y Axis Title=Elevation", "X Axis Title(PF)=Main Channel Distance", "X Axis Title(XS)=Station",
                  "BEGIN DESCRIPTION:", "Uncalibrated software trial with approximated terrain and BCs.",
                  "END DESCRIPTION:", "DSS File=dss"])
    write("g01", geometry_data(domain, [point.coords[0] for point in points], boundaries))
    write("u01", flow_data(boundaries, first_rain))
    write("p01", ["Plan Title=Oct 2025 2D trial", "Program Version=7.00", "Short Identifier=VGTB_TRIAL",
                  "Simulation Date=25OCT2025,0000,31OCT2025,2400", "Geom File=g01", "Flow File=u01",
                  "Subcritical Flow", "CheckData=True", "Computation Interval=30SEC", "Output Interval=1HOUR",
                  "Instantaneous Interval=1HOUR", "Mapping Interval=1HOUR", "Run HTab=-1", "Run UNet=-1",
                  "Run Sediment= 0", "Run PostProcess= 0", "Run WQNet= 0", "Run RASMapper= 0",
                  "UNET Theta=1", "UNET Theta Warmup=1", "UNET ZTol=0.01", "UNET ZSATol=0.01",
                  "UNET MxIter=20", "UNET D2 Cores=4", "UNET D2 Equation=0", f"UNET D2 Name={AREA}",
                  "UNET D2 Cores=4", "UNET D2 Equation=0", "UNET D2 Theta=1", "UNET D2 Theta Warmup=1",
                  "UNET D2 Z Tol=0.01", "UNET D2 Volume Tol=0.01", "UNET D2 Max Iterations=20",
                  "UNET D2 TotalICTime=6", "UNET D2 RampUpFraction=0.5", "UNET D2 TimeSlices=1",
                  "UNET D2 SolverType=Pardiso (Direct)", "HDF Cell Depths=1", "HDF Face Flow=0", "DSS File=dss"])
    write("rasmap", ["<RASMapper>", "  <Version>2.0.0</Version>",
                     r'  <RASProjectionFilename Filename=".\utm49n.prj" />',
                     '  <Geometries Checked="True" Expanded="True">',
                     rf'    <Layer Name="VGTB coarse 2D trial" Type="RASGeometry" Checked="True" Filename=".\{PROJECT}.g01.hdf" />',
                     "  </Geometries>", '  <Terrains Checked="True" Expanded="True">',
                     r'    <Layer Name="TrialTerrain" Type="TerrainLayer" Checked="True" Filename=".\Terrain\TrialTerrain.hdf" />',
                     "  </Terrains>", "  <Units>Metric</Units>", "</RASMapper>"])
    print(OUTPUT / f"{PROJECT}.prj")


if __name__ == "__main__":
    main()
