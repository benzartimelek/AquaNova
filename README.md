# AquaNova AI Swim Analysis

AquaNova is an AI-powered swimming coach and analysis platform. Upload your swim videos and receive instant technique feedback, annotated video overlays, and personalized recommendations to improve your swimming performance.

## Features

- **AI Technique Analysis:** Uses computer vision (OpenCV + MediaPipe) to analyze swim videos for body alignment, stroke efficiency, and kick technique.
- **Annotated Video Feedback:** Generates downloadable videos with pose landmarks and visual feedback overlays.
- **Personalized Recommendations:** Provides actionable tips and drills based on your analysis results.
- **Progress Tracking:** Track goals, achievements, and session stats.
- **Technique Library:** Access curated videos and drills for all strokes and skill levels.
- **Modern UI:** Responsive, mobile-friendly interface built with Tailwind CSS.

## Getting Started

### Prerequisites

- Python 3.11
- [pip](https://pip.pypa.io/en/stable/)

### Installation

1. Clone the repository:

    ```bash
    git clone https://github.com/benzartimelek/AquaNova.git
    cd aquanova-swim-analysis
    ```

2. Install dependencies: (need to have python 3.11)

    ```bash
    pip install -r requirements.txt
    ```

### Running the Server

Start the Flask backend:

```bash
python swim_analysis_server.py