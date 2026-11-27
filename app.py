from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/"model/pneumonia_model.keras"
UPLOAD_DIR=ROOT/"static/uploads"
UPLOAD_DIR.mkdir(parents=True,exist_ok=True)
app=Flask(__name__); app.config["MAX_CONTENT_LENGTH"]=8*1024*1024
model=None

def get_model():
    global model
    if model is None and MODEL_PATH.exists(): model=tf.keras.models.load_model(MODEL_PATH)
    return model

@app.route("/")
def home(): return render_template("index.html")

@app.route("/about")
def about(): return render_template("about.html")

@app.route("/performance")
def performance():
    p=ROOT/"results/metrics.json"; metrics=json.loads(p.read_text()) if p.exists() else None
    return render_template("performance.html",metrics=metrics)

@app.route("/predict",methods=["POST"])
def predict():
    f=request.files.get("xray")
    if not f or not f.filename: return render_template("prediction.html",error="Choose an image first.")
    if Path(f.filename).suffix.lower() not in {".jpg",".jpeg",".png"}:
        return render_template("prediction.html",error="Upload a JPG or PNG image.")
    net=get_model()
    if net is None: return render_template("prediction.html",error="Model not found. Train it first.")
    name=secure_filename(f.filename); path=UPLOAD_DIR/name; f.save(path)
    try:
        img=Image.open(path).convert("RGB").resize((224,224))
        x=np.asarray(img,dtype=np.float32)/255.
        score=float(net.predict(np.expand_dims(x,0),verbose=0)[0][0])
        label="PNEUMONIA" if score>=.5 else "NORMAL"
        confidence=score if score>=.5 else 1-score
        return render_template("prediction.html",result=label,confidence=round(confidence*100,2),image_name=name)
    except Exception:
        return render_template("prediction.html",error="Could not read that image.")

@app.errorhandler(413)
def too_large(_): return render_template("prediction.html",error="Image is too large (8 MB maximum)."),413

if __name__=="__main__": app.run(debug=True)
