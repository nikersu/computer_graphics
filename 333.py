import numpy as np
from PIL import Image, ImageOps
import random
import math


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

    h = len(image)     #x
    w = len(image[0])  #y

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
                #вычисляем z-координату через барицентрические координаты
                z_interpolated = l0 * z0 + l1 * z1 + l2 * z2

                #проверяем z-буфер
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
    # нормализуем вектор направления света
    light_dir_normalized = light_direction / np.linalg.norm(light_direction)

    # вычисляем косинус угла между нормалью и направлением света
    cos_angle = np.dot(normal, light_dir_normalized)

    # грань видима если cos_angle > 0
    return cos_angle > 0


# 13 вычисление цвета на основе освещения
def compute_lighting_color(normal, base_color=(255, 0, 0), light_direction=(0, 0, -1)):
    base_color = np.array(base_color)
    light_direction = np.array(light_direction)

    # нормализуем вектор направления света
    light_dir_normalized = light_direction / np.linalg.norm(light_direction)

    # вычисляем косинус угла между нормалью и направлением света
    cos_angle = np.dot(normal, light_dir_normalized)

    # ограничиваем косинус от 0 до 1
    intensity = max(0, cos_angle)

    # применяем интенсивность к базовому цвету
    color = base_color * intensity

    # преобразуем в целые числа и ограничиваем диапазон
    color = np.clip(color, 0, 255).astype(int)

    return int(color[0]), int(color[1]), int(color[2])


# 15 поворот и сдвиг
def rotate_and_translate(vertex, angles, translation):
    x, y, z = vertex #исходная вершина
    alpha, beta, gamma = angles #углы поворота
    t_x, t_y, t_z = translation #вектор сдвига

    #поворот вокруг оси X
    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(alpha), math.sin(alpha)],
        [0, -math.sin(alpha), math.cos(alpha)]
    ])

    #поворот вокруг оси Y
    Ry = np.array([
        [math.cos(beta),  0, math.sin(beta)],
        [0,               1,              0],
        [-math.sin(beta), 0, math.cos(beta)]
    ])

    #поворот вокруг оси Z
    Rz = np.array([
        [math.cos(gamma), math.sin(gamma), 0],
        [-math.sin(gamma), math.cos(gamma), 0],
        [0, 0, 1]
    ])

    # общая матрица поворота: R = Rx * Ry * Rz
    R = np.dot(Rx, np.dot(Ry, Rz))

    # Вектор вершины
    v = np.array([x, y, z])

    # применяем поворот и сдвиг: X' = R * X + t
    v_transformed = np.dot(R, v) + np.array([t_x, t_y, t_z])

    return v_transformed


# 16 проективное преобразование
def projective_transform(X, Y, Z, a_x, a_y, u_0, v_0):

    # проективное преобразование: [u, v] = [a_x*X/Z + u_0, a_y*Y/Z + v_0]
    # X, Y, Z - мировые координаты точки
    # a_x, a_y - масштаб по осям
    # u_0, v_0 - центр изображения

    #проверяем, что z > 0
    if Z <= 0:
        #если точка за камерой, возвращаем координаты за пределами экрана
        return -1, -1

    #вычисляем экранные координаты
    u = (a_x * X / Z) + u_0
    v = (a_y * Y / Z) + v_0

    return u, v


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


# 10 отрисовка полигонов с проективным преобразованием
def draw_polygons():
    img_size = 1000
    img_mat = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # инициализация z-буфера
    zbuffer = np.full((img_size, img_size), 1000000.0)

    # углы поворота
    alpha = math.radians(30)  # вокруг x
    beta = math.radians(150)   # вокруг Y
    gamma = math.radians(10)  # вокруг z
    angles = (alpha, beta, gamma)

    # сдвиг модели
    #находим границы исходной модели
    v_array = np.array(v)
    x_min, y_min, z_min = v_array.min(0)
    x_max, y_max, z_max = v_array.max(0)

    # вычисляем центр модели
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    # отодвигаем модель от камеры (z)
    t_z = 0.2

    #центрируем по x и y
    t_x = -center_x
    t_y = -center_y

    translation = (t_x, t_y, t_z)

    # параметры проективного преобразования
    a_x = 1000  #масштаб по X
    a_y = 1000  #масштаб по Y
    u_0 = img_size // 2  #центр по X
    v_0 = img_size // 2  #центр по Y


    # базовый цвет
    base_color = (255, 0, 0)


    for polygon in polygons:
        ind1, ind2, ind3 = polygon

        # получаем исходные вершины
        v1_orig, v2_orig, v3_orig = v[ind1], v[ind2], v[ind3]

        # применяем поворот и сдвиг к вершинам
        v1_transformed = rotate_and_translate(v1_orig, angles, translation)
        v2_transformed = rotate_and_translate(v2_orig, angles, translation)
        v3_transformed = rotate_and_translate(v3_orig, angles, translation)

        X1, Y1, Z1 = v1_transformed
        X2, Y2, Z2 = v2_transformed
        X3, Y3, Z3 = v3_transformed


        #вычисляем нормаль для этого треугольника
        normal = compute_normal((X1, Y1, Z1), (X2, Y2, Z2), (X3, Y3, Z3))

        #проверяем видимость грани
        if is_face_visible(normal):


            #вычисляем цвет на основе освещения
            color = compute_lighting_color(normal,base_color)

            #применяем проективное преобразование к вершинам
            screen_x1, screen_y1 = projective_transform(X1, Y1, Z1, a_x, a_y, u_0, v_0)
            screen_x2, screen_y2 = projective_transform(X2, Y2, Z2, a_x, a_y, u_0, v_0)
            screen_x3, screen_y3 = projective_transform(X3, Y3, Z3, a_x, a_y, u_0, v_0)


            #рисуем с z-буфером
            treug_with_zbuffer(img_mat, zbuffer, screen_x1, screen_y1, Z1, screen_x2, screen_y2, Z2, screen_x3, screen_y3, Z3, color)


    img = Image.fromarray(img_mat, mode='RGB')
    img = ImageOps.flip(img)
    img.save('colored_polygons.png')


draw_polygons()