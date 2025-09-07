from ultralytics import YOLO
import cv2

# 1. Load pretrained face detection model (YOLOv8 trained on faces)
model = YOLO("yolov8n-face.pt")  # download from ultralytics hub

def blur_faces(image_path, fake_image_path, output_path="output.png"):
    img = cv2.imread(image_path)
    results = model(img)

    fake_img = cv2.imread(fake_image_path)
    fake_results = model(fake_img)
    

    if len(fake_results) == 0:
        print("No face detected in fake face image!")
        return
    
    fx1, fy1, fx2, fy2 = fake_results[0].boxes.xyxy[0].cpu().numpy()
    donor_face = fake_img[int(fy1):int(fy2), int(fx1):int(fx2)]


    ################################ Blurring the detected image #################################
    # 4. For each detected face → blur region
    # for r in results:
    #     boxes = r.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
    #     for (x1, y1, x2, y2) in boxes:
    #         # crop face region
    #         face = img[int(y1):int(y2), int(x1):int(x2)]
    #         blurred_face = cv2.GaussianBlur(face, (99, 99), 30)
    #         img[int(y1):int(y2), int(x1):int(x2)] = blurred_face # put the blurred face back into the original image


    ############################# Replacing with fake image #################################
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        for (x1, y1, x2, y2) in boxes:
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])  # ensure integers
            w, h = x2 - x1, y2 - y1

            if w <= 0 or h <= 0:
                continue  # skip invalid boxes

            # Resize donor face to match detected face dimensions exactly
            donor_resized = cv2.resize(donor_face, (w, h))

            # Extra safeguard: crop to exact target size
            donor_resized = donor_resized[:h, :w]

            # Replace face in original image
            img[y1:y2, x1:x2] = donor_resized
    
    cv2.imwrite(output_path, img)
    print(f"Blurred image saved to {output_path}")

# Example
blur_faces("person1.png", "fake_face.png", "blurred.png")