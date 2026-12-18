import urllib.request
import numpy as np
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

URL = ""
PLIK_LOKALNY = "ludzie.jpg"


def wczytaj(url, plik):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        dane = urllib.request.urlopen(req).read()
        return cv2.imdecode(np.frombuffer(dane, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print("blad pobierania, uzywam lokalnego:", e)
        return cv2.imread(plik)


def preprocessing(img):
    h, w = img.shape[:2]
    if w > 1024:
        skala = 1024 / w
        img = cv2.resize(img, (1024, int(h * skala)))

    img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def licz_ludzi(model, img, nazwa):
    wyniki = model(img, classes=[0], conf=0.3, verbose=False)[0]
    ile = len(wyniki.boxes)
    narysowany = wyniki.plot()
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(narysowany, cv2.COLOR_BGR2RGB))
    plt.title(f"{nazwa} - wykryto osob: {ile}")
    plt.axis("off")
    plt.show()
    return ile


if __name__ == "__main__":
    img = wczytaj(URL, PLIK_LOKALNY)
    if img is None:
        raise SystemExit("brak obrazu")

    model = YOLO("yolov8n.pt")

    przetworzony = preprocessing(img)

    ile1 = licz_ludzi(model, img, "Bez preprocessingu")
    ile2 = licz_ludzi(model, przetworzony, "Z preprocessingiem")

    print("bez preprocessingu:", ile1)
    print("z preprocessingiem:", ile2)
