import cv2
import numpy as np

def main():
    # --- 1. PATH GAMBAR REFERENSI ---
    ref_image_path = 'CamScanner 03-14-2026 12.06_1 (1).jpg.jpeg'

    # --- 2. INISIALISASI ORB & MATCHER ---
    orb = cv2.ORB_create(nfeatures=500)
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # --- 3. PROSES GAMBAR REFERENSI ---
    ref_img_color = cv2.imread(ref_image_path)
    if ref_img_color is None:
        print(f"Error: Tidak dapat menemukan file referensi di '{ref_image_path}'")
        return

    CAM_W, CAM_H = 640, 480

    # Putar 90 derajat & kecilkan 3x dari ukuran kamera
    ref_img_color = cv2.rotate(ref_img_color, cv2.ROTATE_90_CLOCKWISE)
    REF_W = CAM_W // 3   # ~213
    REF_H = CAM_H // 3   # ~160
    ref_img_color = cv2.resize(ref_img_color, (REF_W, REF_H))

    ref_gray        = cv2.cvtColor(ref_img_color, cv2.COLOR_BGR2GRAY)
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)

    if des_ref is None:
        print("Error: Tidak ada fitur yang ditemukan pada gambar referensi.")
        return

    # --- 4. AKTIFKAN KAMERA ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses kamera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    print("Kamera aktif. Arahkan kamera ke objek referensi.")
    print("Tekan 'q' untuk keluar.")

    font       = cv2.FONT_HERSHEY_SIMPLEX
    COLOR_G    = (0, 255, 0)
    COLOR_Y    = (0, 255, 255)
    COLOR_O    = (0, 165, 255)
    draw_flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal mengambil frame.")
            break

        frame = cv2.resize(frame, (CAM_W, CAM_H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- 5. FILTERING ---
        gaussian_filtered  = cv2.GaussianBlur(gray, (15, 15), 0)
        bilateral_filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # --- 6. DETEKSI & MATCHING ---
        kp_gauss, des_gauss = orb.detectAndCompute(gaussian_filtered, None)
        good_gauss = []
        if des_gauss is not None:
            m = bf.match(des_ref, des_gauss)
            m = sorted(m, key=lambda x: x.distance)
            good_gauss = m[:50]

        kp_bilateral, des_bilateral = orb.detectAndCompute(bilateral_filtered, None)
        good_bilateral = []
        if des_bilateral is not None:
            m = bf.match(des_ref, des_bilateral)
            m = sorted(m, key=lambda x: x.distance)
            good_bilateral = m[:50]

        # --- 7. BUAT PANEL MATCHING (ref kecil kiri | cam kanan) ---
        match_gauss = cv2.drawMatches(
            ref_img_color, kp_ref,
            frame, kp_gauss,
            good_gauss, None,
            matchColor=COLOR_G, flags=draw_flags
        )
        match_bilateral = cv2.drawMatches(
            ref_img_color, kp_ref,
            frame, kp_bilateral,
            good_bilateral, None,
            matchColor=COLOR_G, flags=draw_flags
        )

        # --- 8. LABEL ---
        cv2.putText(match_gauss,
                    f"ORB + Gaussian | Matches: {len(good_gauss)}",
                    (10, CAM_H - 15), font, 0.65, COLOR_Y, 2, cv2.LINE_AA)
        cv2.putText(match_bilateral,
                    f"ORB + Bilateral | Matches: {len(good_bilateral)}",
                    (10, CAM_H - 15), font, 0.65, COLOR_O, 2, cv2.LINE_AA)

        # --- 9. GABUNG HORIZONTAL ---
        gabungan = cv2.hconcat([match_gauss, match_bilateral])

        # Scale down agar muat di layar
        h, w = gabungan.shape[:2]
        scale = min(1.0, 1400 / w, 700 / h)
        if scale < 1.0:
            gabungan = cv2.resize(gabungan, (int(w * scale), int(h * scale)))

        cv2.imshow('ORB Matching: Gaussian vs Bilateral', gabungan)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()