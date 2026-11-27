import argparse, json, random
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

SEED, SIZE, BATCH = 42, (224, 224), 32
CLASSES = ["NORMAL", "PNEUMONIA"]

def collect(root, splits):
    paths, labels = [], []
    for split in splits:
        for label, name in enumerate(CLASSES):
            folder = root / split / name
            if not folder.exists(): raise FileNotFoundError(f"Missing folder: {folder}")
            for p in folder.iterdir():
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    paths.append(str(p)); labels.append(label)
    if not paths: raise RuntimeError(f"No images found in {root}")
    return np.array(paths), np.array(labels, dtype=np.int32)

def load_image(path, label):
    x = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    x.set_shape([None, None, 3])
    return tf.cast(tf.image.resize(x, SIZE), tf.float32) / 255.0, tf.cast(label, tf.float32)

def dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training: ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = tf.keras.Sequential([tf.keras.layers.RandomRotation(.03),
                                   tf.keras.layers.RandomZoom(.06),
                                   tf.keras.layers.RandomTranslation(.03, .03)])
        ds = ds.map(lambda x,y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_model():
    inp = tf.keras.Input((224,224,3))
    x = tf.keras.layers.Rescaling(2., offset=-1.)(inp)
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224,224,3))
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(.4)(x)
    return tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x)), base

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="dataset/chest_xray")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    args = parser.parse_args()
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    root = Path(__file__).resolve().parents[1]
    data_root = (root / args.data_dir).resolve()
    model_dir, result_dir = root/"model", root/"results"
    model_dir.mkdir(exist_ok=True); result_dir.mkdir(exist_ok=True)

    # Merge train + tiny supplied val folder, then make a stratified validation split.
    paths, labels = collect(data_root, ["train", "val"])
    xtr, xval, ytr, yval = train_test_split(paths, labels, test_size=.2, random_state=SEED, stratify=labels)
    xtest, ytest = collect(data_root, ["test"])
    train_ds, val_ds, test_ds = dataset(xtr,ytr,True), dataset(xval,yval), dataset(xtest,ytest)
    weights = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    class_weights = {int(k):float(v) for k,v in zip(np.unique(ytr),weights)}
    print(f"Images: train={len(xtr)}, validation={len(xval)}, test={len(xtest)}")

    model, base_model = build_model()
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.3)]
    def compile_model(lr):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")])
    compile_model(1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weights, callbacks=callbacks)
    base_model.trainable = True
    for layer in base_model.layers[:-30]: layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
    h2 = None
    if args.fine_tune_epochs > 0:
        compile_model(1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, class_weight=class_weights, callbacks=callbacks)

    model.save(model_dir/"pneumonia_model.keras")
    probs = model.predict(test_ds).ravel()
    pred = (probs >= .5).astype(int)
    metrics = {"accuracy":float(accuracy_score(ytest,pred)),
               "precision":float(precision_score(ytest,pred,zero_division=0)),
               "recall":float(recall_score(ytest,pred,zero_division=0)),
               "f1_score":float(f1_score(ytest,pred,zero_division=0)),
               "roc_auc":float(roc_auc_score(ytest,probs)),
               "test_images":int(len(ytest)), "class_names":CLASSES,
               "classification_report":classification_report(ytest,pred,target_names=CLASSES,output_dict=True,zero_division=0)}
    (result_dir/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    cm = confusion_matrix(ytest,pred)
    plt.figure(); plt.imshow(cm); plt.title("Test confusion matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks([0,1],CLASSES); plt.yticks([0,1],CLASSES)
    for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
    plt.tight_layout(); plt.savefig(result_dir/"confusion_matrix.png"); plt.close()
    for key, filename in [("accuracy","accuracy.png"),("loss","loss.png")]:
        train = h1.history[key] + (h2.history[key] if h2 else [])
        val = h1.history["val_"+key] + (h2.history["val_"+key] if h2 else [])
        plt.figure(); plt.plot(train,label="Training"); plt.plot(val,label="Validation")
        plt.title(key.capitalize()); plt.xlabel("Epoch"); plt.legend(); plt.tight_layout()
        plt.savefig(result_dir/filename); plt.close()
    print(json.dumps(metrics,indent=2))
    print("Saved model and results.")

if __name__ == "__main__": main()
