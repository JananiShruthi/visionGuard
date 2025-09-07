from ultralytics import YOLO
import cv2

# 1. Load pretrained face detection model (YOLOv8 trained on faces)
model = YOLO("yolov8n-face.pt")  # download from ultralytics hub

def blur_faces(image_path, output_path="output.png"):
    img = cv2.imread(image_path)
    results = model(img)
    
    # 4. For each detected face → blur region
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        for (x1, y1, x2, y2) in boxes:
            # crop face region
            face = img[int(y1):int(y2), int(x1):int(x2)]
            blurred_face = cv2.GaussianBlur(face, (99, 99), 30)
            img[int(y1):int(y2), int(x1):int(x2)] = blurred_face # put the blurred face back into the original image
    
    cv2.imwrite(output_path, img)
    print(f"Blurred image saved to {output_path}")

# Example
blur_faces("person1.png", "blurred.png")
