import json
from pathlib import Path
import numpy as np, tensorflow as tf, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

def main():
    root=Path(__file__).resolve().parents[1]; test=root/"dataset/chest_xray/test"
    model_path=root/"model/pneumonia_model.keras"; out=root/"results"; out.mkdir(exist_ok=True)
    if not model_path.exists(): raise FileNotFoundError("Run training/train.py first.")
    paths=[]; labels=[]; names=["NORMAL","PNEUMONIA"]
    for y,name in enumerate(names):
        folder=test/name
        if not folder.exists(): raise FileNotFoundError(folder)
        for p in folder.iterdir():
            if p.suffix.lower() in {".jpg",".jpeg",".png"}: paths.append(str(p)); labels.append(y)
    def load(p,y):
        x=tf.io.decode_image(tf.io.read_file(p),channels=3,expand_animations=False); x.set_shape([None,None,3])
        return tf.cast(tf.image.resize(x,(224,224)),tf.float32)/255., y
    ds=tf.data.Dataset.from_tensor_slices((paths,labels)).map(load).batch(32)
    model=tf.keras.models.load_model(model_path); probs=model.predict(ds).ravel(); y=np.array(labels); pred=(probs>=.5).astype(int)
    m={"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
       "recall":float(recall_score(y,pred,zero_division=0)),"f1_score":float(f1_score(y,pred,zero_division=0)),
       "roc_auc":float(roc_auc_score(y,probs)),"test_images":len(y),"class_names":names,
       "classification_report":classification_report(y,pred,target_names=names,output_dict=True,zero_division=0)}
    (out/"metrics.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    cm=confusion_matrix(y,pred); plt.figure(); plt.imshow(cm); plt.title("Test confusion matrix")
    plt.xticks([0,1],names); plt.yticks([0,1],names)
    for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
    plt.tight_layout(); plt.savefig(out/"confusion_matrix.png"); plt.close()
    print(json.dumps(m,indent=2))
if __name__=="__main__": main()
