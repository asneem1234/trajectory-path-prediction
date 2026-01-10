# NGSIM US 101 Dataset

This directory contains the NGSIM (Next Generation Simulation) US 101 vehicle trajectory dataset.

## Dataset Information

- **Location**: US 101 Highway, Los Angeles, California
- **Time Period**: 7:50 AM - 8:35 AM (45 minutes)
- **Vehicles Tracked**: ~6,000 vehicles
- **Sampling Rate**: 10 Hz (0.1 second intervals)
- **File Size**: ~160 MB

## Files

- `trajectories-0750am-0805am.txt` - Main trajectory data file (NOT included in git due to size)
- `trajectory-data-dictionary.htm` - Data format documentation
- `data-analysis-report-0750-0805.pdf` - Analysis report

## Download Instructions

The main data file `trajectories-0750am-0805am.txt` is excluded from the repository due to its large size (159.88 MB).

### Option 1: Official Source
Download from the FHWA NGSIM website:
- [NGSIM Program](https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm)
- Select "US 101" dataset
- Extract the trajectory file to this directory

### Option 2: Alternative Sources
The dataset is also available from various research repositories and mirrors.

## Data Format

The file is a comma-separated text file with 18 columns per row:
1. Vehicle_ID
2. Frame_ID
3. Total_Frames
4. Global_Time
5. Local_X
6. Local_Y
7. Global_X
8. Global_Y
9. Vehicle_Length
10. Vehicle_Width
11. Vehicle_Class (1=motorcycle, 2=auto, 3=truck)
12. Velocity (feet/second)
13. Acceleration (feet/second²)
14. Lane_ID
15. Preceding_Vehicle
16. Following_Vehicle
17. Space_Headway (feet)
18. Time_Headway (seconds)

## Usage

Once downloaded, the data loader will automatically use this file:

```python
from src.data.ngsim_loader import load_ngsim_us101

# Automatically loads from ./data/trajectories-0750am-0805am.txt
X, y, vehicle_ids = load_ngsim_us101()
```

## Citation

If you use this dataset in your research, please cite:

```
@misc{ngsim2007,
  title={Next Generation Simulation (NGSIM) Vehicle Trajectories},
  author={{US Department of Transportation}},
  year={2007},
  publisher={Federal Highway Administration}
}
```
