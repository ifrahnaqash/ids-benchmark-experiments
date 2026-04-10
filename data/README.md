# data/

Datasets are **not included** in this repository due to size and licensing.
Download each dataset from its official source and place it as described below.

## Directory structure expected

```
data/
├── nslkdd/
│   ├── KDDTrain+.csv
│   └── KDDTest+.csv
├── unsw_nb15/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
├── cicids2017/
│   └── merged.csv          ← merge daily CSVs first (see below)
├── botiot/
│   └── UNSW_2018_IoT_Botnet_Full5pc_1.csv
└── toniot/
    └── Train_Test_Network.csv
```

## Download links

| Dataset | URL | Notes |
|---|---|---|
| NSL-KDD | https://www.unb.ca/cic/datasets/nsl.html | Download `NSL-KDD.zip` |
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset | Training and testing set CSVs |
| CIC-IDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html | MachineLearningCSV.zip |
| BoT-IoT | https://research.unsw.edu.au/projects/bot-iot-dataset | Use the 5% sample files |
| ToN-IoT | https://research.unsw.edu.au/projects/toniot-datasets | Network dataset |

## CIC-IDS2017: merging daily files

The dataset is distributed as one CSV per day. Merge before running notebooks:

```python
import pandas as pd
import glob

files = glob.glob('data/cicids2017/raw/*.csv')
dfs   = [pd.read_csv(f, low_memory=False) for f in files]
merged = pd.concat(dfs, ignore_index=True)
merged.to_csv('data/cicids2017/merged.csv', index=False)
print(f'Merged {len(files)} files → {len(merged):,} rows')
```

## NSL-KDD: header note

Depending on which version you download, the CSV may or may not include
a header row. If there is no header, the notebook will need the column
names added manually. Refer to the KDD Cup 1999 feature documentation
for the 41-feature schema.

## Label columns by dataset

These are pre-configured in the notebooks. Provided here for reference:

| Dataset | Label column | Notes |
|---|---|---|
| NSL-KDD | `label` | Multiclass: normal, DoS, Probe, R2L, U2R |
| UNSW-NB15 | `label` | Binary (0/1); `attack_cat` for multiclass |
| CIC-IDS2017 | `Label` | Note capital L; strip whitespace |
| BoT-IoT | `category` | Attack category column |
| ToN-IoT | `label` | Binary (0/1) |
