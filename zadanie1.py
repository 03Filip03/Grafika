import urllib.request
import numpy as np
import cv2
import matplotlib.pyplot as plt

URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Lemon.jpg/1024px-Lemon.jpg"
PLIK_LOKALNY = "obraz.jpg"

try:
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    dane = urllib.request.urlopen(req).read()
    img = cv2.imdecode(np.frombuffer(dane, np.uint8), cv2.IMREAD_COLOR)
except Exception as e:
    print("nie udalo sie pobrac, probuje lokalny:", e)
    img = cv2.imread(PLIK_LOKALNY)

if img is None:
    raise SystemExit("brak obrazu :(")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("Oryginal")
plt.axis("off")
plt.show()

h, w = img.shape[:2]
maly = cv2.resize(img, (w // 2, h // 2))
szary = cv2.cvtColor(maly, cv2.COLOR_BGR2GRAY)

obrocony = cv2.rotate(szary, cv2.ROTATE_90_CLOCKWISE)

plt.imshow(obrocony, cmap="gray")
plt.title("Wynik: 50% + grayscale + obrot 90")
plt.axis("off")
plt.show()

print("shape:", obrocony.shape)
print("dtype:", obrocony.dtype)
print(obrocony)
