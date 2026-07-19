from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

app = FastAPI()

# Load model
model = joblib.load('model_penyiraman.pkl')

# Setup database
engine = create_engine('sqlite:///hanjeli.db')
Base = declarative_base()

class RiwayatSensor(Base):
    __tablename__ = 'riwayat_sensor'
    id = Column(Integer, primary_key=True)
    soil_pH = Column(Float)
    temperature_C = Column(Float)
    rainfall_mm = Column(Float)
    humidity = Column(Float)
    sunlight_hours = Column(Float)
    status = Column(String)
    confidence = Column(Float)
    waktu = Column(DateTime, default=datetime.now)

Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

# Schema input
class SensorData(BaseModel):
    soil_pH: float
    temperature_C: float
    rainfall_mm: float
    humidity: float
    sunlight_hours: float

@app.get("/")
def root():
    return {"message": "API Monitoring Penyiraman Hanjeli"}

@app.post("/predict")
def predict(data: SensorData):
    input_df = pd.DataFrame([{
        'soil_pH': data.soil_pH,
        'temperature_C': data.temperature_C,
        'rainfall_mm': data.rainfall_mm,
        'humidity_%': data.humidity,
        'sunlight_hours': data.sunlight_hours
    }])

    hasil = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]
    status = "perlu_disiram" if hasil == 1 else "tidak_perlu"
    confidence = round(float(max(prob)) * 100, 2)

    # Simpan ke database
    session = Session()
    riwayat = RiwayatSensor(
        soil_pH=data.soil_pH,
        temperature_C=data.temperature_C,
        rainfall_mm=data.rainfall_mm,
        humidity=data.humidity,
        sunlight_hours=data.sunlight_hours,
        status=status,
        confidence=confidence
    )
    session.add(riwayat)
    session.commit()
    session.close()

    return {
        "status": status,
        "perlu_disiram": bool(hasil),
        "confidence": confidence
    }

@app.get("/riwayat")
def riwayat():
    session = Session()
    data = session.query(RiwayatSensor).order_by(RiwayatSensor.waktu.desc()).limit(10).all()
    session.close()
    return [
        {
            "id": d.id,
            "soil_pH": d.soil_pH,
            "temperature_C": d.temperature_C,
            "rainfall_mm": d.rainfall_mm,
            "humidity": d.humidity,
            "sunlight_hours": d.sunlight_hours,
            "status": d.status,
            "confidence": d.confidence,
            "waktu": d.waktu
        }
        for d in data
    ]