# ML Agent

A minimal Python ML agent: train a scikit-learn model, persist it, and serve
predictions live over HTTP with FastAPI.

## Layout

```
ml_agent/
  agent.py         # MLAgent class (train / predict / save / load)
  train.py         # CLI to train on Iris (default) or a custom CSV
  app.py           # FastAPI app that serves predictions
  requirements.txt
  Dockerfile
```

## 1. Install

```bash
cd ml_agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run commands from the repo root so `python -m ml_agent.train` resolves the
package correctly.

## 2. Train

Train on the bundled Iris demo dataset:

```bash
python -m ml_agent.train
```

Or on your own CSV (last column is the target unless `--target` is given):

```bash
python -m ml_agent.train --csv path/to/data.csv --target my_label
```

The trained pipeline is saved to `ml_agent/artifacts/model.joblib`.

## 3. Serve live

```bash
uvicorn ml_agent.app:app --host 0.0.0.0 --port 8000
```

Check it:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records":[{"sepal length (cm)":5.1,"sepal width (cm)":3.5,"petal length (cm)":1.4,"petal width (cm)":0.2}]}'
```

Interactive docs: http://localhost:8000/docs

## 4. Deploy

### Docker (works on any container host)

```bash
docker build -f ml_agent/Dockerfile -t ml-agent .
docker run -p 8000:8000 ml-agent
```

The image trains the model at build time, so the container boots
ready-to-serve.

### Cloud options

Any platform that runs containers will work — pick whichever you already use:

- **Fly.io**: `fly launch --dockerfile ml_agent/Dockerfile`
- **Google Cloud Run**: `gcloud run deploy ml-agent --source .`
- **AWS App Runner / ECS Fargate**: push the image to ECR, point the service at it
- **Render / Railway**: connect the repo, set the Dockerfile path to `ml_agent/Dockerfile`

Set `MODEL_PATH` via env var if you mount the model from a volume or object
store instead of baking it into the image.

## Customizing the model

Edit `MLAgent._build_pipeline` in `agent.py` to swap the estimator (e.g.
`GradientBoostingClassifier`, `LogisticRegression`, or an XGBoost model).
Everything else — training, persistence, serving — stays the same.
