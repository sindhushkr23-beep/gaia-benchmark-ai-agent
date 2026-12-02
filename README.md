---
title: GAIA Benchmark AI Agent
emoji: 📊
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
hf_oauth: true
---

# GAIA Level 1 AI Evaluation Agent

A multimodal Gradio-based AI evaluation agent built and deployed on Hugging Face Spaces using Python and the Gemini API (with AI-based code generation) as the final capstone project for the **Hugging Face AI Agents Course**.

## Live Demo
- **Hugging Face Space:** [https://huggingface.co/spaces/sindhushekar23/Gaia-benchmark-agent](https://huggingface.co/spaces/sindhushekar23/Gaia-benchmark-agent)

## Benchmark Result
- **Score:** **35% (7/20)** on the GAIA Level 1 validation benchmark subset (clearing the 30% passing threshold for course certification).

## Features & Capabilities
- **Automated Evaluation Pipeline:** Fetches benchmark tasks (`GET /questions`), downloads task attachments (`GET /files/{task_id}`), generates exact-match answers, and submits results (`POST /submit`).
- **Multimodal & Multi-Format File Handling:**
  - **Spreadsheets (`.csv`, `.xlsx`, `.xls`):** Uses `pandas` and dynamically generated Python scripts to compute exact tabular answers.
  - **PDF Documents (`.pdf`):** Extracts text across pages via `pypdf`.
  - **Images & Audio (`.png`, `.jpg`, `.webp`, `.mp3`, `.wav`, `.m4a`, `.ogg`):** Encodes binary attachments and passes them directly to Gemini's multimodal endpoint.
  - **Python Scripts (`.py`):** Executes attached scripts safely via subprocess to capture stdout.
- **External Knowledge Tools:**
  - **Web Search & Page Extraction:** Searches the web via DuckDuckGo (`ddgs`) and parses clean text from linked pages.
  - **Wikipedia Lookup:** Queries the Wikipedia API for entity summaries and background context.
  - **YouTube Transcripts:** Extracts video transcripts via `youtube-transcript-api` when YouTube links appear in questions.
- **Exact-Match Formatting & Rate-Limit Resilience:** Strips prefixes, quotes, and trailing punctuation to match GAIA's strict grading format, with automatic model fallback and retry backoff for API rate limits.

## Project Structure
```text
├── app.py              # Gradio UI, GAIA API client, multimodal tools, and agent logic
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
