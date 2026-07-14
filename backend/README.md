# Backend — FastAPI

A FastAPI backend server with scikit-learn model inference support.

---

## Prerequisites

- Python 3.8 or higher
- `pip` (comes with Python)

---

## Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd backend
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the App

```bash
uvicorn main:app --reload
```

The API will be available at **http://localhost:8000**

Interactive API docs at **http://localhost:8000/docs**

---

## Stopping the Server

Press `Ctrl + C` in the terminal to stop the server.

---

## Deactivating the Virtual Environment

```bash
deactivate
```

---

## File Structure

```
backend/
├── __pycache__/                # Python cache (auto-generated)
├── .venv/                      # Virtual environment (not committed to Git)
├── .gitignore                  # Git ignore rules
├── main.py                     # FastAPI application entry point
├── requirements.txt            # Python dependencies
├── sfn_complete_pipeline.pkl   # Trained ML pipeline (joblib/pickle)
└── README.md                   # Project documentation
```

---

## requirements.txt

```txt
fastapi
uvicorn[standard]
pydantic==2.11.4
scikit-learn==1.6.1
joblib==1.5.3
pandas==2.2.2
numpy==2.0.2
python-multipart==0.0.20
```

---

## API Endpoints

| Method | Endpoint  | Description            |
|--------|-----------|------------------------|
| GET    | `/`       | Health check           |
| GET    | `/docs`   | Swagger UI (auto-docs) |
| POST   | `/predict`| Run model inference    |

---

## Notes

- `sfn_complete_pipeline.pkl` is the serialized scikit-learn pipeline loaded by `main.py` for predictions.
- Use `python-multipart` for handling file/form uploads in FastAPI.
- `pydantic` v2 is used for request/response validation.
