# Intellligent-Traffic-Congestion-And-Monitoring-System-Using-Computer-Vision
**Project Description: Intelligent Traffic Congestion and Monitoring System Using Computer Vision**  The project aims to develop an intelligent traffic monitoring system using computer vision and AI to detect, count, and monitor vehicles in real time. It analyzes traffic footage to estimate vehicle density.

# Intelligent Traffic Congestion Detection and Monitoring System

### HCLTech B.Tech Project

**Submitted by:** Himali Yadav  
**Roll Number:** 2300320210024  
**Department:** Electrical and Electronics Engineering  
**Institution:** ABES Engineering College, Ghaziabad  
**Project Mentor:** Dr. Pavan Khetrapal

## Project Overview

This project uses computer vision and deep learning to analyse recorded road traffic videos. It detects vehicles, calculates frame-level vehicle counts and classifies traffic congestion into LOW, MEDIUM and HIGH categories.

## Technologies Used

- Python
- YOLOv8n (Ultralytics)
- OpenCV
- Streamlit
- Pandas
- Plotly

## Vehicle Detection

The system detects the following COCO vehicle classes:

| Class ID | Vehicle |
|---|---|
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

## Congestion Classification

| Vehicles detected per frame | Level |
|---|---|
| 0–7 | LOW |
| 8–14 | MEDIUM |
| 15 or more | HIGH |

These are configurable prototype thresholds, not official traffic-capacity standards.

## Main Features

- Recorded traffic video upload
- Automatic vehicle detection
- Frame-by-frame vehicle counting
- Congestion classification
- Vehicle-category analysis
- Interactive Streamlit dashboard
- Annotated video generation
- CSV report generation and download

## Project Structure

```text
Traffic_Congestion_Detection/
│
├── app.py
├── detection.py
├── requirements.txt
├── README.md
├── yolov8n.pt
│
├── videos/
│   └── traffic_india.mp4
│
└── results/
    ├── traffic_data.csv
    └── detected_traffic.mp4
```

## Installation

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Run the Dashboard

```bash
python -m streamlit run app.py
```

## Run Batch Detection

Place the input video at `videos/traffic_india.mp4`, then run:

```bash
python detection.py
```

The generated CSV and annotated video are saved in the `results/` folder.

## Project Scope and Limitations

The current prototype processes recorded videos. It does not currently implement live CCTV streaming, unique vehicle tracking, speed estimation or physical traffic-signal control.

Detection performance can vary with lighting, camera angle, occlusion and video quality. Vehicle counts are frame-level detections and do not represent unique vehicles.

## Future Enhancements

- Live CCTV integration
- Vehicle tracking
- Vehicle speed estimation
- Lane-wise traffic analysis
- Real-time monitoring and alerts
- Intelligent traffic-management integration

## References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
