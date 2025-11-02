import argparse
import numpy as np
from src.model import load_model
from src.data_loader import load_iris_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Iris sınıflandırma için tahmin aracı")
    parser.add_argument(
        "--features",
        nargs=4,
        type=float,
        required=True,
        metavar=("sepal_length", "sepal_width", "petal_length", "petal_width"),
        help="4 adet numerik özellik girin"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    model = load_model()
    _, _, target_names = load_iris_dataset()
    features = np.array(args.features).reshape(1, -1)
    pred = model.predict(features)[0]
    class_name = target_names[pred]
    print(f"Predicted class: {class_name}")

if __name__ == "__main__":
    main()
