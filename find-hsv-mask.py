import cv2
import numpy as np

# ----------------------------
# Image
# ----------------------------
img = cv2.imread("media/sample-screenshot.png")  # Resim yolunu değiştir

if img is None:
    raise Exception("Resim okunamadı.")

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

h, w = img.shape[:2]

window_name = "HSV Inspector"

# ----------------------------
# Zoom & Pan
# ----------------------------
zoom = 1.0
min_zoom = 0.5
max_zoom = 20.0

offset_x = 0
offset_y = 0

dragging = False
last_mouse = (0, 0)


# ----------------------------
# Mouse Callback
# ----------------------------
def mouse(event, x, y, flags, param):
    global zoom
    global offset_x, offset_y
    global dragging
    global last_mouse

    # Sol tuş bas
    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        last_mouse = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        dragging = False

    elif event == cv2.EVENT_MOUSEMOVE:

        # Sürükleme
        if dragging:
            dx = x - last_mouse[0]
            dy = y - last_mouse[1]

            offset_x += dx
            offset_y += dy

            last_mouse = (x, y)

    # Mouse wheel
    elif event == cv2.EVENT_MOUSEWHEEL:

        old_zoom = zoom

        if flags > 0:
            zoom *= 1.15
        else:
            zoom /= 1.15

        zoom = np.clip(zoom, min_zoom, max_zoom)

        # Mouse noktası sabit kalsın
        scale = zoom / old_zoom

        offset_x = int(x - scale * (x - offset_x))
        offset_y = int(y - scale * (y - offset_y))


cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse)

while True:

    # Zoom uygulanmış görüntü
    scaled = cv2.resize(
        img,
        None,
        fx=zoom,
        fy=zoom,
        interpolation=cv2.INTER_NEAREST
    )

    sh, sw = scaled.shape[:2]

    canvas = np.zeros_like(scaled)

    x1 = max(offset_x, 0)
    y1 = max(offset_y, 0)

    sx = max(-offset_x, 0)
    sy = max(-offset_y, 0)

    copy_w = min(sw - sx, sw - x1)
    copy_h = min(sh - sy, sh - y1)

    if copy_w > 0 and copy_h > 0:
        canvas[y1:y1+copy_h, x1:x1+copy_w] = scaled[
            sy:sy+copy_h,
            sx:sx+copy_w
        ]

    mx, my = cv2.getWindowImageRect(window_name)[:2]

    mouse_x, mouse_y = cv2.getWindowImageRect(window_name)[:2]

    x, y = cv2.getWindowImageRect(window_name)[:2]

    # Mouse pozisyonu
    mx, my = cv2.getWindowImageRect(window_name)[0:2]

    mouse_pos = cv2.getWindowImageRect(window_name)

    # Gerçek mouse koordinatını al
    x_mouse, y_mouse = last_mouse

    img_x = int((x_mouse - offset_x) / zoom)
    img_y = int((y_mouse - offset_y) / zoom)

    if 0 <= img_x < w and 0 <= img_y < h:

        b, g, r = img[img_y, img_x]
        hh, ss, vv = hsv[img_y, img_x]

        cv2.circle(
            canvas,
            (int(img_x * zoom + offset_x),
             int(img_y * zoom + offset_y)),
            5,
            (0, 0, 255),
            2
        )

        cv2.rectangle(canvas, (5, 5), (430, 95), (255, 255, 255), -1)

        cv2.putText(
            canvas,
            f"Pixel : ({img_x},{img_y})",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

        cv2.putText(
            canvas,
            f"HSV : ({hh},{ss},{vv})",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

        cv2.putText(
            canvas,
            f"BGR : ({b},{g},{r})",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

    cv2.imshow(window_name, canvas)

    key = cv2.waitKey(20)

    if key == 27:
        break

cv2.destroyAllWindows()