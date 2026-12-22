# Plant Leaf Disease Classifier

Work in progress. Goal: a web app that recognises 38 crop/disease classes from a leaf photo and
shows, with Grad-CAM, which part of the leaf the model looked at.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

Download only the colour images (about 800 MB) from the
[official PlantVillage repository](https://github.com/spMohanty/PlantVillage-Dataset):

```powershell
cd data
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git
git -C PlantVillage-Dataset -c core.longpaths=true sparse-checkout set raw/color
cd ..
```

Check the split and the input pipeline:

```powershell
python src/data.py --data-dir data/PlantVillage-Dataset/raw/color --quick
pytest
```

The split keeps all photos of the same physical leaf together, to avoid data leakage. See
[notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb).

## Training

Full training runs on a free Kaggle GPU: import
[notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) into Kaggle and follow its first cell.

To check locally that the code runs (3 classes, ~100 images, 1 epoch, CPU; the score is meaningless):

```powershell
python src/train.py --data-dir data/PlantVillage-Dataset/raw/color --quick --image-size 64
```
