import cv2 as cv
import numpy as np
import math

img = cv.imread(cv.samples.findFile('lignes.jpg'))
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
edges = cv.Canny(gray, 50, 150, apertureSize=5)
lines = cv.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=3, maxLineGap=3)
# ce programme détecte les lignes dans une image et calcule l'angle de chaque ligne par rapport à l'axe horizontal. Il utilise la transformée de Hough pour détecter les lignes et la fonction atan2 pour calculer l'angle en degrés. Les lignes détectées sont ensuite tracées sur l'image originale avec leur angle affiché à côté.
for line in lines:
    x1= line[0]
    y1= line[1]
    x2=line[2]
    y2 = line[3]

    angle = math.degrees(math.atan2(y2-y1, x2-x1))
    angle = angle % 180

    print(f"Angle : {angle:.2f} degrés")

    cv.line(img, (x1,y1), (x2,y2), (0,255,0), 2)
    cv.putText(img, f"{angle:.1f}°", (x1,y1),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

cv.imshow("Lignes et angles", img)
cv.imwrite('houghlines5.jpg', img)

cv.waitKey(0)
cv.destroyAllWindows()
