# Doordristi

Open-source wildlife recognition model service for the Northern Western Ghats biodiversity platform.

Doordristi identifies Western Ghats species from a photo, and bird species from audio, through a small FastAPI service. It powers the live platform at https://indradhanu-main.vercel.app

## Model

- YOLOv8n classification model, fine-tuned from `yolov8n-cls` pretrained weights
- 14 classes: 13 Western Ghats species plus Human
- 2,999 training and validation images, collected from iNaturalist research-grade observations, Creative Commons licensed photos only
- Validation results: **88.4% top-1 accuracy, 97.6% top-5 accuracy**
- Full details, per-class accuracy and known weaknesses: [MODEL_CARD.md](MODEL_CARD.md)

Classes: Asian Elephant, Barking Deer, Bengal Tiger, Fire-tufted Barbet, Human, Indian Gaur, Indian Giant Squirrel, Indian Leopard, Indian Peafowl, Malabar Gliding Frog, Malabar Pied Hornbill, Malabar Whistling Thrush, Sambar Deer, Wild Boar.

## API

| Route | Method | What it does |
|---|---|---|
| `/` | GET | Service info |
| `/health` | GET | Health check, model and weights status |
| `/predict` | POST | Multipart image upload. Returns species, scientific name, class, confidence, `is_verified` (confidence at or above 0.65), threshold and top 3 predictions |
| `/predict-audio` | POST | Audio upload up to 10 MB. BirdNET detections at or above 0.25 confidence |

## Run locally

```bash
pip install -r api/requirements.txt
cd api
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000/health

## Repository layout

```
api/main.py            FastAPI service
api/requirements.txt   Python dependencies
api/species.json       Species metadata for the 14 classes
weights/best.pt        Trained model weights (v2)
render.yaml            Render deployment config
training/              Dataset collection, preparation and training scripts
MODEL_CARD.md          Model details, metrics and limitations
```

## Training pipeline

The `training/` folder holds the reproducible pipeline:

- `collect_dataset.py` collects Creative Commons licensed, research-grade iNaturalist observations per species
- `prep_dataset.py` builds the train and validation split
- `train_model_v2.py` fine-tunes the classifier and reports validation metrics

## Deployment

The service deploys on Render using `render.yaml`. Build command `pip install -r api/requirements.txt`, start command `cd api && uvicorn main:app --host 0.0.0.0 --port $PORT`, health check at `/health`.

## Known limitations

- Whole-image classification only, no bounding boxes yet
- Ungulates (Gaur, Sambar Deer, Wild Boar) are the main confusion zone in poor light and partial frames
- Validation photos are daylight field photos, so night camera-trap images will score lower until camera-trap data is added

## License

MIT. See [LICENSE](LICENSE).

Maintained by Kunal Singhal.
