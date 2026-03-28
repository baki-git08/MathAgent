from fastapi import FastAPI
from routes import router

app = FastAPI(title="MathAgent API")

app.include_router(router)
print("RUNNING...")


@app.get("/")
def home():
    return {"message": "MathAgent API is running 🚀"}