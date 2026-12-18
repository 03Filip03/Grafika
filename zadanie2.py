import urllib.request
import numpy as np
import cv2
import matplotlib.pyplot as plt

URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Lemon.jpg?width=960"
PLIK_LOKALNY = "obraz.jpg"


def wczytaj(url, plik):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        dane = urllib.request.urlopen(req).read()
        return cv2.imdecode(np.frombuffer(dane, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print("blad pobierania, uzywam lokalnego:", e)
        return cv2.imread(plik)


def rysuj_histogramy(img_bgr, tytul=""):
    szary = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3))
    ax[0].hist(szary.ravel(), 256, [0, 256], color="gray")
    ax[0].set_title("Cale zdjecie (gray)")
    for i, (kolor, nazwa) in enumerate(zip(["b", "g", "r"], ["B", "G", "R"])):
        h = cv2.calcHist([img_bgr], [i], None, [256], [0, 256])
        ax[i + 1].plot(h, color=kolor)
        ax[i + 1].set_title("Kanal " + nazwa)
    fig.suptitle(tytul)
    plt.tight_layout()
    plt.show()


def ocen_jakosc(img_bgr):
    szary = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    srednia = szary.mean()
    std = szary.std()
    cienie = np.mean(szary <= 5) * 100
    swiatla = np.mean(szary >= 250) * 100

    problemy = []
    if srednia < 80:
        problemy.append("za ciemne")
    elif srednia > 180:
        problemy.append("za jasne")
    if std < 40:
        problemy.append("niski kontrast")
    if cienie > 5:
        problemy.append("duzo zaczernionych pikseli (przyciete cienie)")
    if swiatla > 5:
        problemy.append("duzo przepalonych pikseli (przyciete swiatla)")

    print(f"srednia={srednia:.1f}, std={std:.1f}, cienie={cienie:.1f}%, swiatla={swiatla:.1f}%")

    if len(problemy) == 0:
        ocena = "DOBRE"
    elif len(problemy) == 1:
        ocena = "SREDNIE"
    else:
        ocena = "SLABE"
    return ocena, problemy


def popraw(img_bgr, problemy):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    wynik = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    gamma = 1.0
    if "za ciemne" in problemy:
        gamma = 1.5
    elif "za jasne" in problemy:
        gamma = 0.7
    tab = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(wynik, tab)


if __name__ == "__main__":
    img = wczytaj(URL, PLIK_LOKALNY)
    if img is None:
        raise SystemExit("brak obrazu")

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Oryginal")
    plt.axis("off")
    plt.show()
    rysuj_histogramy(img, "Histogramy - oryginal")

    ocena, problemy = ocen_jakosc(img)
    print("Ocena:", ocena)
    print("Problemy:", problemy if problemy else "brak")

    if ocena != "DOBRE":
        nowy = popraw(img, problemy)
        plt.imshow(cv2.cvtColor(nowy, cv2.COLOR_BGR2RGB))
        plt.title("Po poprawie")
        plt.axis("off")
        plt.show()
        rysuj_histogramy(nowy, "Histogramy - po poprawie")
        print("Ocena po poprawie:", ocen_jakosc(nowy)[0])
