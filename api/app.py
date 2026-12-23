
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from api.routes import router


BASE_DIR = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="Clinical Deterioration Research API",
    version="0.1.0",
    description=(
        "Experimental mortality prediction research prototype "
        "using XGBoost and isotonic calibration."
    ),
)

app.include_router(router)


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(
        BASE_DIR / "frontend" / "hospital_deterioration_demo.html",
        media_type="text/html",
    )
