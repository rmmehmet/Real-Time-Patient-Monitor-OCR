"""
HSV Maske Aracı
----------------
Bir resim üzerinde tıkladığınız pikselin HSV değerini okur, o renge göre
cv2.inRange() için gerekli lower/upper HSV sınırlarını otomatik hesaplar
ve maskeyi anlık olarak ekranda gösterir.

Kullanım:
    python hsv_mask_picker.py yol/resim.jpg

    Resim yolu vermezseniz, script varsayılan olarak webcam (0) açar.

Kontroller:
    - Sol tık        : o pikselin rengini seç, HSV aralığını hesapla
    - Trackbar'lar   : H / S / V toleransını canlı ayarla
    - "s" tuşu       : seçili lower/upper değerlerini terminale ve
                       mask_values.txt dosyasına yazdır
    - "q" / ESC      : çıkış
"""

import sys
import cv2
import numpy as np

WINDOW_MAIN = "Resim (tikla)"
WINDOW_MASK = "Maske"
WINDOW_CTRL = "Ayarlar"

# Global durum
state = {
    "hsv_img": None,
    "bgr_img": None,
    "picked_hsv": None,   # (h, s, v) tiklanan pikselin degeri
    "picked_xy": None,    # tiklanan nokta (x, y) - ekranda gostermek icin
    "lower": np.array([0, 0, 0]),
    "upper": np.array([179, 255, 255]),
}


def nothing(x):
    pass


def create_controls():
    cv2.namedWindow(WINDOW_CTRL)
    cv2.resizeWindow(WINDOW_CTRL, 400, 150)
    # Tolerans trackbarlari (H icin 0-90, S ve V icin 0-125 arasi mantikli)
    cv2.createTrackbar("H tolerans", WINDOW_CTRL, 10, 90, nothing)
    cv2.createTrackbar("S tolerans", WINDOW_CTRL, 60, 125, nothing)
    cv2.createTrackbar("V tolerans", WINDOW_CTRL, 60, 125, nothing)


def compute_bounds(h, s, v):
    """Secilen HSV pikseline gore lower/upper sinirlarini tolerans ile hesaplar."""
    h_tol = cv2.getTrackbarPos("H tolerans", WINDOW_CTRL)
    s_tol = cv2.getTrackbarPos("S tolerans", WINDOW_CTRL)
    v_tol = cv2.getTrackbarPos("V tolerans", WINDOW_CTRL)

    # OpenCV'de H: 0-179, S ve V: 0-255
    h_low = h - h_tol
    h_high = h + h_tol

    s_low = max(0, s - s_tol)
    s_high = min(255, s + s_tol)

    v_low = max(0, v - v_tol)
    v_high = min(255, v + v_tol)

    # H dairesel oldugu icin (kirmizi 0 civarinda "sarar"), tasma durumunu ayri ele aliyoruz
    if h_low < 0 or h_high > 179:
        # iki parcali (wrap-around) maske gerekebilir; burada basit tutmak icin
        # sinirlari 0-179 araligina kirpiyoruz. Kirmizi gibi sinir renkler icin
        # terminaldeki uyariyi okuyun.
        wrap = True
    else:
        wrap = False

    h_low_clamped = max(0, h_low)
    h_high_clamped = min(179, h_high)

    lower = np.array([h_low_clamped, s_low, v_low], dtype=np.uint8)
    upper = np.array([h_high_clamped, s_high, v_high], dtype=np.uint8)
    return lower, upper, wrap


def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        hsv_img = state["hsv_img"]
        if hsv_img is None:
            return
        if y >= hsv_img.shape[0] or x >= hsv_img.shape[1]:
            return
        h, s, v = hsv_img[y, x]
        state["picked_hsv"] = (int(h), int(s), int(v))
        state["picked_xy"] = (x, y)

        # --- Direkt, sade cikti: tiklanan rengin HSV sayilari ---
        print("\n================= SECILEN RENK =================")
        print(f"Konum        : x={x}, y={y}")
        print(f"H (0-179)    : {h}")
        print(f"S (0-255)    : {s}")
        print(f"V (0-255)    : {v}")
        print("==================================================")

        update_bounds_and_print()


def update_bounds_and_print():
    if state["picked_hsv"] is None:
        return
    h, s, v = state["picked_hsv"]
    lower, upper, wrap = compute_bounds(h, s, v)
    state["lower"] = lower
    state["upper"] = upper

    print(f"lower_hsv = np.array([{lower[0]}, {lower[1]}, {lower[2]}])")
    print(f"upper_hsv = np.array([{upper[0]}, {upper[1]}, {upper[2]}])")
    if wrap:
        print("UYARI: Bu renk H ekseninde 0/179 sinirinda ('sariyor' - orn. kirmizi).")
        print("       Tek inRange yetmeyebilir, iki maske alip OR ile birlestirmeniz gerekebilir:")
        print("       mask1 = cv2.inRange(hsv, (0,S_low,V_low), (H_high_mod_179,S_high,V_high))")
        print("       mask2 = cv2.inRange(hsv, (H_low_mod_179,S_low,V_low), (179,S_high,V_high))")
        print("       mask  = cv2.bitwise_or(mask1, mask2)")


def save_to_file():
    lower, upper = state["lower"], state["upper"]
    with open("mask_values.txt", "w", encoding="utf-8") as f:
        f.write("lower_hsv = np.array([{}, {}, {}])\n".format(*lower))
        f.write("upper_hsv = np.array([{}, {}, {}])\n".format(*upper))
    print("mask_values.txt dosyasina kaydedildi.")


def main():
    create_controls()
    cv2.namedWindow(WINDOW_MAIN)
    cv2.setMouseCallback(WINDOW_MAIN, mouse_callback)

    use_camera = len(sys.argv) < 2
    cap = None
    static_frame = None

    if use_camera:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Webcam acilamadi. Bir resim yolu vererek tekrar deneyin:")
            print("  python hsv_mask_picker.py resim.jpg")
            return
    else:
        path = sys.argv[1]
        static_frame = cv2.imread(path)
        if static_frame is None:
            print(f"Resim okunamadi: {path}")
            return

    print("Kontroller: sol tik = renk sec | 's' = kaydet | 'q'/ESC = cikis")

    while True:
        if use_camera:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = static_frame.copy()

        state["bgr_img"] = frame
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        state["hsv_img"] = hsv

        # Tolerans trackbar canli degistiginde maskeyi guncelle
        if state["picked_hsv"] is not None:
            h, s, v = state["picked_hsv"]
            lower, upper, wrap = compute_bounds(h, s, v)
            state["lower"], state["upper"] = lower, upper
            mask = cv2.inRange(hsv, lower, upper)
            result = cv2.bitwise_and(frame, frame, mask=mask)
            cv2.imshow(WINDOW_MASK, mask)

            # Secili renk onizlemesi ve bilgi metni
            preview = frame.copy()

            # Ust bilgi satiri (lower/upper sinirlari)
            info = f"L:{tuple(int(i) for i in lower)}  U:{tuple(int(i) for i in upper)}"
            cv2.putText(preview, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 2, cv2.LINE_AA)

            # Tiklanan noktanin tam uzerinde HSV sayilarini direkt goster
            if state["picked_xy"] is not None:
                px, py = state["picked_xy"]
                h, s, v = state["picked_hsv"]
                cv2.circle(preview, (px, py), 6, (0, 0, 255), 2)

                lines = [f"H:{h}", f"S:{s}", f"V:{v}"]
                tx, ty = px + 12, py - 12
                for i, line in enumerate(lines):
                    y_pos = ty + i * 22
                    # okunabilirlik icin siyah dolgu + beyaz yazi
                    cv2.putText(preview, line, (tx, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(preview, line, (tx, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_MAIN, preview)
        else:
            cv2.imshow(WINDOW_MAIN, frame)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:  # 'q' veya ESC
            break
        elif key == ord('s'):
            save_to_file()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()