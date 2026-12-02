---
title: QualCheckerAI
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.0.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# 🤖 QualCheckerAI — Class Recording Quality Evaluator

An AI-powered instructional quality auditor built with **Gradio** and **Google Gemini** that evaluates recorded classes, lectures, and tutorials across five core teaching and production dimensions.

## ✨ Features
- **Multimodal Media Analysis:** Accepts direct audio/video uploads (`MP4`, `MP3`, `WAV`, `M4A`) or direct media URLs.
- **Level-Calibrated Rubric:** Adjusts evaluation criteria automatically based on course level (**Beginner**, **Intermediate**, or **Advanced**).
- **Transcript Grounding:** Optional transcript input to verify exact spoken quotes, filler density, and terminology clarity.
- **Evidence-Based Scorecard:** Scores 5 dimensions (`1–5` scale) with timestamped strengths, flaws, an overall rating (**Poor**, **Average**, **Good**, or **Excellent**), and top actionable fixes.

## ⚙️ Setup & Configuration
1. **API Key:** Set `GEMINI_API_KEY` in a local `.env` file (for local runs) or in **Space Settings → Variables and secrets** (for Hugging Face Spaces).
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run Locally:**
   ```bash
   python app.py
   ```
Working on it. 
