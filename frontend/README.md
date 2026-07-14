# Streamlit App

A lightweight Python web application built with [Streamlit](https://streamlit.io).

***

## Prerequisites

- Python 3.8 or higher
- `pip` (comes with Python)

***

## Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd frontend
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

> If you don't have a `requirements.txt` yet, install Streamlit directly:
> ```bash
> pip install streamlit
> ```

***

## Running the App

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501** in your browser.

***

## Stopping the App

Press `Ctrl + C` in the terminal to stop the Streamlit server.

***

## Deactivating the Virtual Environment

```bash
deactivate
```

***

## File Structure

```
frontend/
├── .venv/            # Virtual environment (not committed to Git)
├── .gitignore        # Git ignore rules
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

***

## requirements.txt (Minimal)

```txt
streamlit
```