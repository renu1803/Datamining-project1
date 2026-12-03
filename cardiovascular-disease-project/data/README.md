# Data

The dataset is not included in this repository.

1. Download the **Cardiovascular Disease dataset** from Kaggle:
   https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
2. Extract the archive and copy `cardio_train.csv` into this `data/` folder.

The file is semicolon-separated and contains about 70,000 patient records with these columns:

| Column | Description |
|---|---|
| `id` | Patient identifier (dropped before modelling) |
| `age` | Age in **days** |
| `gender` | 1 = women, 2 = men |
| `height` | Height in cm |
| `weight` | Weight in kg |
| `ap_hi` | Systolic blood pressure |
| `ap_lo` | Diastolic blood pressure |
| `cholesterol` | 1 normal, 2 above normal, 3 well above normal |
| `gluc` | Glucose: 1 normal, 2 above normal, 3 well above normal |
| `smoke` | Smoker (0/1) |
| `alco` | Alcohol intake (0/1) |
| `active` | Physically active (0/1) |
| `cardio` | **Target**: presence of cardiovascular disease (0/1) |
