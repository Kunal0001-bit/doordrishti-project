# Doordristi Species Model, Model Card

## What it is

YOLOv8n classification model, fine-tuned from `yolov8n-cls` pretrained weights, that identifies 13 Northern Western Ghats species plus Human from a photo. It is served by the FastAPI service in `api/` and powers https://indradhanu-main.vercel.app

## Classes (14)

Asian Elephant, Barking Deer, Bengal Tiger, Fire-tufted Barbet, Human, Indian Gaur, Indian Giant Squirrel, Indian Leopard, Indian Peafowl, Malabar Gliding Frog, Malabar Pied Hornbill, Malabar Whistling Thrush, Sambar Deer, Wild Boar.

## Dataset

2,999 images across the 14 classes. Species photos come from iNaturalist research-grade observations, Creative Commons licensed photos only. The Human class was added in v2 so the platform can tell people apart from wildlife in field photos.

## Results (validation split)

- **Top-1 accuracy: 88.4%**
- **Top-5 accuracy: 97.6%**
- Human class accuracy: 79.6%

Per-class accuracy:

| Species | Accuracy |
|---|---|
| Malabar Whistling Thrush | 100.0% |
| Malabar Gliding Frog | 97.7% |
| Fire-tufted Barbet | 97.6% |
| Indian Giant Squirrel | 95.1% |
| Bengal Tiger | 93.2% |
| Indian Leopard | 89.8% |
| Asian Elephant | 88.6% |
| Malabar Pied Hornbill | 88.4% |
| Indian Peafowl | 86.0% |
| Sambar Deer | 86.0% |
| Wild Boar | 80.9% |
| Human | 79.6% |
| Indian Gaur | 75.0% |
| Barking Deer | 73.9% |

## Known weaknesses

- The ungulate cluster is the confusion zone: Indian Gaur, Sambar Deer and Wild Boar are large dark-bodied animals that resemble each other in poor light and partial frames. Barking Deer scores lowest at 73.9%.
- Validation photos are iNaturalist field photos, mostly daylight and human-taken. Real camera-trap images, night, infrared and partial animals, will score lower until camera-trap data is added.
- Whole-image classification only: no bounding boxes yet. Detection is the next phase.

## Intended use

Biodiversity monitoring and education for the Western Ghats: species identification from field photos on the Doordristi platform. Not intended for enforcement, medical, or safety-critical decisions. Predictions below the 0.65 confidence threshold are returned as unverified by the API.

## Files

- `weights/best.pt`, the trained v2 model
- `api/species.json`, species metadata for the 14 classes
- `training/`, dataset collection, preparation and training scripts
