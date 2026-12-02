import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt


img = cv.imread("image.jpg")

# Lit les paramètres de calibration de la caméra depuis le fichier
with open("parametres_calibration_robot.npy", "rb") as f:
    np.load(f)  
    mtx = np.load(f)
    dist = np.load(f)

# correction de la distorsion de l'image
img = cv.undistort(img, mtx, dist, None, mtx)

# Cliquer sur les 4 coins de la zone, dans l'ordre : haut-gauche, haut-droit, bas-droit, bas-gauche
# permet de calculer l'homographie entre les coordonnées de l'image et les coordonnées réelles au sol
plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
plt.title("Cliquer sur les 4 coins de la zone")
points_image = np.array(plt.ginput(4), dtype=np.float32)
plt.close()

# la taille de la zone en cm
largeur = 80
hauteur = 120

# coordonnées reélless au sol
points_reels = np.float32(
    [
        [0, 0], 
        [largeur, 0], 
        [largeur, hauteur], 
        [0, hauteur]
    ]
)

# Calcul de l'homographie entre les coordonnées de l'image et les coordonnées réelles au sol
H, mask_homography = cv.findHomography(points_image, points_reels)

# Segmentation des objets de couleur bleue et rouge dans l'image
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
mask = cv.inRange(hsv, (100, 100, 50), (130, 255, 255)) | cv.inRange(hsv, (160, 100, 100), (180, 255, 255))

# Recherche des objets et calcul de leur centre
nb, etiquettes = cv.connectedComponents(mask)

for i in range(1, nb):
    y, x = np.where(etiquettes == i) # coordonnées des pixels de l'objet

    x_reel, y_reel = cv.perspectiveTransform(np.array([[[np.mean(x), np.mean(y)]]], dtype=np.float32), H)[0][0]

    print(
        "Objet", i, ": position {",
        round(float(x_reel), 2), ";",
        round(float(y_reel), 2), "} cm"
    )
    cv.circle(img, (int(np.mean(x)), int(np.mean(y))), 5, (0, 255, 0), -1)

# Affiche les résultats
cv.imshow("Masque des objets", mask)
cv.imshow("Objets localises", img)
cv.waitKey(0)
cv.destroyAllWindows()
