# Pneumonia CNN Project

Educational student project using MobileNetV2 transfer learning to classify the Kaggle chest X-ray dataset categories NORMAL and PNEUMONIA.

## Dataset structure
Place the extracted dataset at `dataset/chest_xray/` with `train/`, `val/`, and `test/`, each containing `NORMAL/` and `PNEUMONIA/`.

## Windows setup (run from project root)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train
```powershell
python training/train.py --data-dir dataset/chest_xray
```
For a quick code check only:
```powershell
python training/train.py --data-dir dataset/chest_xray --epochs 2 --fine-tune-epochs 1
```
The script combines train and val, makes a stratified validation split, and keeps test separate. It saves the model in `model/` and metrics/graphs in `results/`.

## Evaluate again
```powershell
python training/evaluate.py
```

## Start website
```powershell
python app.py
```
Open `http://127.0.0.1:5000`.

## Medical disclaimer
For education only; not a medical device, not clinically validated, and not for diagnosis or treatment decisions.
