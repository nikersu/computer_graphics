import numpy as np
from PIL import Image, ImageOps

#считываем вершины из файла
file = open('model_1.obj')
v=[]         #вершины
polygons=[]  #полигоны
for s in file:
    sp=s.split()

    #вершины
    if sp and sp[0]=='v':
        v.append([float(sp[1]),float(sp[2]),float(sp[3])])

    #полигоны
    elif sp and sp[0] == 'f':
        ind=[]
        for elem in sp[1:]:
            elem_index = int(elem.split('/')[0])
            ind.append(elem_index - 1)

        polygons.append(ind)

file.close()




#создаем изображение
img_size = 1000
img_mat = np.zeros((img_size, img_size, 3), dtype=np.uint8)

#масштаб и смещение
scale = 9000
offset_x = 500
offset_y = 10

#4
# for vertex in v:
#     x, y, z = vertex
#
#     img_x = int(x * scale + offset_x)
#     img_y = int(y * scale + offset_y)
#
#     #отрисовываем точки
#     if 0 <= img_x < img_size and 0 <= img_y < img_size:
#         img_mat[img_y, img_x] = [255, 255, 255]#white

#6
def bresen(ing_mat,x0,y0,x1,y1,color):

    x0,x1,y0,y1 = int(round(x0)),int(round(x1)),int(round(y0)),int(round(y1))

    xchange = False
    if (abs(x0 - x1) < abs(y0 - y1)):
        x0, y0 = y0, x0
        x1, y1 = y1, x1
        xchange = True

    if (x0 > x1):
        x0, x1 = x1, x0
        y0, y1 = y1, y0

    y = y0
    dy = 2 * abs(y1 - y0)
    derror = 0.0
    y_update = 1 if y1 > y0 else -1

    for x in range(x0, x1 + 1):
        if (xchange):
            img_mat[x, y] = color
        else:
            img_mat[y, x] = color

        derror += dy
        if (derror > (x1 - x0)):
            derror -= 2 * (x1 - x0)
            y += y_update


for polygon in polygons:
    for i in range(len(polygon)):

        ind1 = polygon[i]
        ind2 = polygon[(i + 1) % len(polygon)]

        x1, y1, z1 = v[ind1]
        x2, y2, z2 = v[ind2]

        screen_x1 = x1 * scale + offset_x
        screen_y1 = y1 * scale + offset_y
        screen_x2 = x2 * scale + offset_x
        screen_y2 = y2 * scale + offset_y

        bresen(img_mat, screen_x1, screen_y1, screen_x2, screen_y2, [255, 255, 255])


img = Image.fromarray(img_mat, mode='RGB')
img = ImageOps.flip(img)
img.save('krokik.png')














