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


# 8 отрисовка треугольников с z-буфером, текстурой и освещением Гуро
def treug_with_zbuffer(image, zbuffer, x0, y0, z0, u0, v0, intensity0, x1, y1, z1, u1, v1, intensity1, x2, y2, z2, u2, v2, intensity2,texture):
    xmin = min(x0, x1, x2)
    xmax = max(x0, x1, x2)
    ymin = min(y0, y1, y2)
    ymax = max(y0, y1, y2)

    h = len(image)
    w = len(image[0])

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
                z_interpolated = l0 * z0 + l1 * z1 + l2 * z2
                if z_interpolated < zbuffer[y, x]:
                    # интерполяция текстурных координат
                    u = l0 * u0 + l1 * u1 + l2 * u2
                    v = l0 * v0 + l1 * v1 + l2 * v2

                    # получение цвета из текстуры
                    tex_x = int(u * (texture.shape[1] - 1))
                    tex_y = int(v * (texture.shape[0] - 1))

                    # обеспечиваем попадание в границы текстуры
                    tex_x = max(0, min(tex_x, texture.shape[1] - 1))
                    tex_y = max(0, min(tex_y, texture.shape[0] - 1))

                    texture_color = texture[tex_y, tex_x]

                    # интерполяция интенсивности по Гуро
                    intensity = l0 * intensity0 + l1 * intensity1 + l2 * intensity2

                    # применяем освещение к текстуре
                    if intensity < 0:
                        # умножаем цвет текстуры на интенсивность
                        color = texture_color * (-intensity)
                    else:
                        color = texture_color

                    image[y, x] = color
                    zbuffer[y, x] = z_interpolated


# 11 вычисление нормали к поверхности треугольника
def compute_normal(v0, v1, v2):
    vec1 = np.array([v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]])
    vec2 = np.array([v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]])
    normal = np.cross(vec1, vec2)
    norm_length = np.linalg.norm(normal)
    if norm_length > 0:
        normal = normal / norm_length
    return normal


# 17 вычисление нормалей вершин для Гуро
def compute_vertex_normals(v, polygons):
    vertex_normals = [np.zeros(3) for _ in range(len(v))]

    for polygon in polygons:
        ind1, ind2, ind3 = polygon[0], polygon[1], polygon[2]
        v1, v2, v3 = v[ind1], v[ind2], v[ind3]
        face_normal = compute_normal(v1, v2, v3)

        vertex_normals[ind1] += face_normal
        vertex_normals[ind2] += face_normal
        vertex_normals[ind3] += face_normal

    for i in range(len(vertex_normals)):
        norm_length = np.linalg.norm(vertex_normals[i])
        if norm_length > 0:
            vertex_normals[i] /= norm_length

    return vertex_normals


# 15 поворот и сдвиг
def rotate_and_translate(vertex, angles, translation):
    x, y, z = vertex
    alpha, beta, gamma = angles
    t_x, t_y, t_z = translation

    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(alpha), math.sin(alpha)],
        [0, -math.sin(alpha), math.cos(alpha)]
    ])

    Ry = np.array([
        [math.cos(beta), 0, math.sin(beta)],
        [0, 1, 0],
        [-math.sin(beta), 0, math.cos(beta)]
    ])

    Rz = np.array([
        [math.cos(gamma), math.sin(gamma), 0],
        [-math.sin(gamma), math.cos(gamma), 0],
        [0, 0, 1]
    ])

    R = np.dot(Rx, np.dot(Ry, Rz))
    v = np.array([x, y, z])
    v_transformed = np.dot(R, v) + np.array([t_x, t_y, t_z])

    return v_transformed


# 16 проективное преобразование
def projective_transform(X, Y, Z, a_x, a_y, u_0, v_0):
    if Z <= 0:
        return -1, -1
    u = (a_x * X / Z) + u_0
    v = (a_y * Y / Z) + v_0
    return u, v


# загружаем модель с текстурными координатами
file = open('model_1.obj')
v = []         # вершины
vt = []        # текстурные координаты
polygons = []  # полигоны с индексами вершин и текстур
# vn 0 0 0         > координаты нормалей
# v  0.1 0.2 0.3   > вершина
# vt 0.5 0.6       > текстурная координата
# f 1/10 2/11 3/12 > полигон: вершина1/текстура1 вершина2/текстура

for s in file:
    sp = s.split()

    if sp and sp[0] == 'v':
        v.append([float(sp[1]), float(sp[2]), float(sp[3])])

    elif sp and sp[0] == 'vt':
        vt.append([float(sp[1]), float(sp[2])])

    elif sp and sp[0] == 'f':
        vertex_indices = []
        tex_indices = []

        for elem in sp[1:4]:  # берем только 3 вершины
            parts = elem.split('/')
            vertex_indices.append(int(parts[0]) - 1)

            # берем индекс текстуры (вторая позиция)
            if len(parts) > 1 and parts[1]:
                tex_indices.append(int(parts[1]) - 1)
            else:
                tex_indices.append(0)

        #сохраняем
        polygon_data = vertex_indices + tex_indices
        polygons.append(polygon_data)

file.close()


#загружаем текстуру
texture_img = Image.open("bunny-atlas.jpg")
texture = np.array(texture_img)

#функция с текстурированием и освещением Гуро
def draw_polygons():
    img_size = 1000
    img_mat = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    zbuffer = np.full((img_size, img_size), 1000000.0)

    #углы
    alpha = math.radians(0)   #X
    beta = math.radians(150)  #Y
    gamma = math.radians(0)   #Z
    angles = (alpha, beta, gamma)

    #сдвиг
    translation = (0, -0.05, 0.5)

    a_x = 3000
    a_y = 3000
    u_0 = img_size // 2
    v_0 = img_size // 2

    #вычисляем нормали вершин для освещения Гуро
    vertex_normals = compute_vertex_normals(v, polygons)

    #направление света
    light_direction = np.array([0, 0, 1])
    light_dir_normalized = light_direction / np.linalg.norm(light_direction)

    #вычисляем интенсивность для каждой вершины
    vertex_intensities = []
    for normal in vertex_normals:
        intensity = np.dot(normal, light_dir_normalized)
        vertex_intensities.append(intensity)

    #трансформируем вершины
    transformed_vertices = []
    for vertex in v:
        v_transformed = rotate_and_translate(vertex, angles, translation)
        transformed_vertices.append(v_transformed)

    for polygon in polygons:

        ind1, ind2, ind3, tex1, tex2, tex3 = polygon

        v1_transformed = transformed_vertices[ind1]
        v2_transformed = transformed_vertices[ind2]
        v3_transformed = transformed_vertices[ind3]

        X1, Y1, Z1 = v1_transformed
        X2, Y2, Z2 = v2_transformed
        X3, Y3, Z3 = v3_transformed

        normal = compute_normal((X1, Y1, Z1), (X2, Y2, Z2), (X3, Y3, Z3))
        cos_angle = np.dot(normal, light_dir_normalized) / np.linalg.norm(normal)

        if cos_angle < 0:
            #текстурные координаты
            u1, v1 = vt[tex1] if tex1 < len(vt) else (0, 0)
            u2, v2 = vt[tex2] if tex2 < len(vt) else (0, 0)
            u3, v3 = vt[tex3] if tex3 < len(vt) else (0, 0)

            v1 = 1.0 - v1  #инверсия по вертикали
            v2 = 1.0 - v2
            v3 = 1.0 - v3

            #интенсивности вершин для Гуро
            intensity1 = vertex_intensities[ind1]
            intensity2 = vertex_intensities[ind2]
            intensity3 = vertex_intensities[ind3]

            screen_x1, screen_y1 = projective_transform(X1, Y1, Z1, a_x, a_y, u_0, v_0)
            screen_x2, screen_y2 = projective_transform(X2, Y2, Z2, a_x, a_y, u_0, v_0)
            screen_x3, screen_y3 = projective_transform(X3, Y3, Z3, a_x, a_y, u_0, v_0)

            if screen_x1 >= 0 and screen_y1 >= 0 and screen_x2 >= 0 and screen_y2 >= 0 and screen_x3 >= 0 and screen_y3 >= 0:
                treug_with_zbuffer(img_mat, zbuffer, screen_x1, screen_y1, Z1, u1, v1, intensity1, screen_x2, screen_y2, Z2, u2, v2, intensity2, screen_x3, screen_y3, Z3, u3, v3, intensity3, texture)

    img = Image.fromarray(img_mat, mode='RGB')
    img = ImageOps.flip(img)
    img.save('textured.png')

draw_polygons()
