import numpy as np
from PIL import Image, ImageOps
import random


# 7 барицентрические координаты
def bar_coordinats(x, y, x0, y0, x1, y1, x2, y2):
    l0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    l1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
    l2 = 1.0 - l1 - l0
    return (l0, l1, l2)


# 8 отрисовка треугольников с z-буфером
def treug_with_zbuffer(image, zbuffer, x0, y0, z0, x1, y1, z1, x2, y2, z2, color):
    # 1
    xmin = min(x0, x1, x2)
    xmax = max(x0, x1, x2)
    ymin = min(y0, y1, y2)
    ymax = max(y0, y1, y2)

    h = len(image)  # x
    w = len(image[0])  # y

    if xmin < 0:
        xmin = 0
    if ymin < 0:
        ymin = 0
    if xmax >= w:
        xmax = w - 1
    if ymax >= h:
        ymax = h - 1

    ymin = int(ymin)
    ymax = int(ymax)
    xmin = int(xmin)
    xmax = int(xmax)

    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            l0, l1, l2 = bar_coordinats(x, y, x0, y0, x1, y1, x2, y2)
            if l0 >= 0 and l1 >= 0 and l2 >= 0:
                # вычисляем z-координату
                z_interpolated = l0 * z0 + l1 * z1 + l2 * z2

                # проверяем z-буфер
                if z_interpolated < zbuffer[y, x]:
                    # обновляем пиксель и z-буфер
                    image[y, x] = color
                    zbuffer[y, x] = z_interpolated


# 11 вычисление нормали к поверхности треугольника
def compute_normal(v0, v1, v2):
    # векторы сторон треугольника
    vec1 = np.array([v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]])
    vec2 = np.array([v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]])

    #векторное произведение
    normal = np.cross(vec1, vec2)

    #нормализуем вектор нормали
    norm_length = np.linalg.norm(normal)
    if norm_length > 0:
        normal = normal / norm_length

    return normal


# 12 проверка видимости грани
def is_face_visible(normal, light_direction=np.array([0, 0, -1])):
    #нормализуем вектор направления света
    light_dir_normalized = light_direction / np.linalg.norm(light_direction)

    # вычисляем косинус угла между нормалью и направлением света
    cos_angle = np.dot(normal, light_dir_normalized)

    # грань видима если cos > 0
    return cos_angle > 0


# 13 вычисление цвета на основе освещения
def compute_lighting_color(normal, base_color=np.array([-255, 0, 0]), light_direction=np.array([0, 0, -1])):

    # нормализуем вектор направления света
    light_dir_normalized = light_direction / np.linalg.norm(light_direction)#длина вектора

    # вычисляем косинус угла между нормалью и направлением света
    cos_angle = np.dot(normal, light_dir_normalized)

    # ограничиваем косинус от 0 до 1
    intensity = max(0, cos_angle)

    # применяем интенсивность к базовому цвету
    color = base_color * intensity

    # преобразуем в целые числа и ограничиваем диапазон
    color = np.clip(color, 0, 255).astype(int)

    return color.tolist()


# считываем вершины из файла
file = open('model_1.obj')
v = []         # вершины
polygons = []  # полигоны
for s in file:
    sp = s.split()

    # вершины
    if sp and sp[0] == 'v':
        v.append([float(sp[1]), float(sp[2]), float(sp[3])])

    # полигоны
    elif sp and sp[0] == 'f':
        ind = []
        for elem in sp[1:]:
            elem_index = int(elem.split('/')[0])
            ind.append(elem_index - 1)
        polygons.append(ind)

file.close()


# 9 тестирование отрисовки треугольников
def test_triangles():
    img_size = 1000
    img_mat = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # обычный треугольник
    treug_with_zbuffer(img_mat, np.full((img_size, img_size), 1000.0),100, 100, 0, 400, 100, 0, 250, 400, 0, [255, 255, 0])

    # треугольник за границами
    treug_with_zbuffer(img_mat, np.full((img_size, img_size), 1000.0),-50, -50, 0, 600, 200, 0, 300, 600, 0, [255, 0, 0])

    # маленький треугольник
    treug_with_zbuffer(img_mat, np.full((img_size, img_size), 1000.0),200, 200, 0, 220, 200, 0, 210, 220, 0, [0, 255, 0])

    img = Image.fromarray(img_mat, mode='RGB')
    img = ImageOps.flip(img)
    img.save('test_triangles.png')


# 10 отрисовка полигонов с z-буфером и освещением
def draw_polygons():
    img_size = 1000
    img_mat = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # инициализация z-буфера
    zbuffer = np.full((img_size, img_size), 1000000.0)

    # масштаб и смещение
    scale = 9000
    offset_x = 500
    offset_y = 10

    #for polygon in polygons:
        # генерируем случайный цвет
        #color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]

    #базовый цвет
    base_color = np.array([255, 255, 255])


    for polygon in polygons:
        ind1, ind2, ind3 = polygon
        x1, y1, z1 = v[ind1]
        x2, y2, z2 = v[ind2]
        x3, y3, z3 = v[ind3]

        #вычисляем нормаль для этого треугольника
        normal = compute_normal((x1, y1, z1), (x2, y2, z2), (x3, y3, z3))

        #проверяем видимость грани
        if is_face_visible(normal):

            #вычисляем цвет на основе освещения
            color = compute_lighting_color(normal, base_color)



            screen_x1 = x1 * scale + offset_x
            screen_y1 = y1 * scale + offset_y
            screen_x2 = x2 * scale + offset_x
            screen_y2 = y2 * scale + offset_y
            screen_x3 = x3 * scale + offset_x
            screen_y3 = y3 * scale + offset_y

            #используем z-координаты из исходных вершин
            treug_with_zbuffer(img_mat, zbuffer,screen_x1, screen_y1, z1,screen_x2, screen_y2, z2,screen_x3, screen_y3, z3,color)


    img = Image.fromarray(img_mat, mode='RGB')
    img = ImageOps.flip(img)
    img.save('colored_polygons.png')


test_triangles()

draw_polygons()




