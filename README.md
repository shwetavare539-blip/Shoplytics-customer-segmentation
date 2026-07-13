# Shoplytics Streamlit Deployment

## Files required in the same folder

- `app.py`
- `requirements.txt`
- `shoplytics_random_forest_segment_classifier.pkl`

## Test locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy using Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and the `.pkl` model file.
3. Open Streamlit Community Cloud and create a new app.
4. Select the repository, branch, and `app.py`.
5. Deploy the app.

The model must use the feature columns:
`Recency`, `Frequency`, and `Monetary`.
