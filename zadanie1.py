# Zadanie 1 - podstawy operacji na obrazach w Pythonie
import urllib.request
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. wczytanie obrazu zdalnego (URL z Wikimedia Commons, kategoria Lemon)
# jak link nie dziala to wstaw inny z https://commons.wikimedia.org/wiki/Category:Lemon
# (wybierz miniaturke max 1024px szerokosci)
URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Lemon.jpg/1024px-Lemon.jpg"
PLIK_LOKALNY = "obraz.jpg"  # opcjonalnie: obraz lokalny

try:
    # wikimedia wymaga user-agenta, inaczej blokuje
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    dane = urllib.request.urlopen(req).read()
    img = cv2.imdecode(np.frombuffer(dane, np.uint8), cv2.IMREAD_COLOR)
except Exception as e:
    print("nie udalo sie pobrac, probuje lokalny:", e)
    img = cv2.imread(PLIK_LOKALNY)

if img is None:
    raise SystemExit("brak obrazu :(")

# opencv wczytuje w BGR, matplotlib chce RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. wyswietlenie oryginalu
plt.imshow(img_rgb)
plt.title("Oryginal")
plt.axis("off")
plt.show()

# 3. zmniejszenie rozdzielczosci o 50% + grayscale
h, w = img.shape[:2]
maly = cv2.resize(img, (w // 2, h // 2))
szary = cv2.cvtColor(maly, cv2.COLOR_BGR2GRAY)

# 4. obrot o 90 stopni
obrocony = cv2.rotate(szary, cv2.ROTATE_90_CLOCKWISE)

# 5. wyswietlenie wyniku
plt.imshow(obrocony, cmap="gray")
plt.title("Wynik: 50% + grayscale + obrot 90")
plt.axis("off")
plt.show()

# 6. macierz obrazu jako tablica liczb
print("shape:", obrocony.shape)
print("dtype:", obrocony.dtype)
print(obrocony)
