# Professor datasets — discovery summary

## Priority (most important)

### 1) Traffic Violation Detection Dataset (Kaggle)
- URL: https://www.kaggle.com/datasets/guisahanes/traffic-violation-detection-dataset
- Size: ~192 MB (good for first fine-tune)
- Format: **YOLO already** (images/ + labels/ + data.yaml)
- Split: 5,254 train / 1,470 val
- **23 classes**: person, car, truck, bus, motorcycle, red/green light, stop sign, no entry, no overtaking, speed limits 20–120, no left/right turn, no stopping, no u-turn
- Role in PFA: main starter dataset for detection of vehicles + signs/lights useful for violation context

### 2) Traffic-Object (Kaggle)
- URL: https://www.kaggle.com/datasets/tailength/traffic-object
- Size: ~**14 GB** (heavy; use after first model works)
- Format: YOLO
- ~24k images, 11 classes: Vehicle, Bus, Bicycle, Person, Engine, Truck, Tricycle, Obstacle, Pothole, Traffic Light, Traffic Sign
- Role: more road-object diversity / robustness (imbalanced)

## Support datasets (Roboflow Universe)

### 3) traffic-violation-detection (secure-protect)
- URL: https://universe.roboflow.com/secure-protect/traffic-violation-detection-j6bwp
- ~318–768 images, classes include: number plate, illegal overtaking, illegal parking, illegal u turn, no helmet, red light violation, traffic light red
- Role: **plates + violation-oriented labels** (important for our privacy-gated OCR path)

### 4) Krispi (public-mbdpy)
- URL: https://universe.roboflow.com/public-mbdpy/krispi-skcr3
- ~768 images, seatbelt-related classes (car, seatbelt on/off, windshield)
- Role: optional extra violation type (seatbelt) — secondary

### 5) traffic law violation (zaine)
- URL: https://universe.roboflow.com/zaine/traffic-law-violation
- ~9.9k images (Universe page metadata looks messy; verify classes after download)
- Role: extra volume / plate-related support — verify labels after export

## Training plan
1. Fine-tune **YOLO11n** first on dataset (1) — fast, already YOLO format
2. Add Roboflow (3) for plates/violations after export to YOLO
3. Optionally mix / transfer from (2) when disk/time allow (14 GB)
