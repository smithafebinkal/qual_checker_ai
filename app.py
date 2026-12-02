import os
import tempfile
import time
from dotenv import load_dotenv
from google import genai
import gradio as gr
import requests
from google.genai import types  # Add this import at the top of app.py

# Initialize the Gemini client (automatically reads GEMINI_API_KEY from environment)
load_dotenv()
client = genai.Client()


def download_from_url(url):
  """Downloads a direct audio/video file from a URL to a temporary local path."""
  response = requests.get(url, stream=True, timeout=30)
  response.raise_for_status()
  # Guess extension or default to .mp4
  ext = os.path.splitext(url.split("?")[0])[1] or ".mp4"
  tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
  for chunk in response.iter_content(chunk_size=8192):
    tmp.write(chunk)
  tmp.close()
  return tmp.name


def evaluate_class_recording(uploaded_file, media_url):
  temp_file_path = None
  uploaded_gemini_file = None

  try:
    # 1. Determine input source
    if uploaded_file is not None:
      file_path = uploaded_file
    elif media_url and media_url.strip():
      temp_file_path = download_from_url(media_url.strip())
      file_path = temp_file_path
    else:
      return (
          "⚠️ Please upload a class recording or provide a direct media link."
      )

    # 2. Upload the media file to Gemini File API
    uploaded_gemini_file = client.files.upload(file=file_path)

    # Wait for video/audio processing to complete on Google's servers
    while uploaded_gemini_file.state.name == "PROCESSING":
      time.sleep(2)
      uploaded_gemini_file = client.files.get(name=uploaded_gemini_file.name)

    if uploaded_gemini_file.state.name == "FAILED":
      return "❌ Failed to process the media file. Ensure it is a valid audio or video format."

    # 3. Strict, calibrated rubric prompt (forces flaws & sub-scores BEFORE the final label)
    prompt = """
    You are a strict instructional quality auditor evaluating a class recording. 
    Do NOT be overly polite. Most average, unedited, or monotonous recordings are "Average" or "Poor". Reserve "Good" and "Excellent" only for recordings that genuinely meet high teaching and production standards.

    Step 1: Score each of the following 5 criteria from 1 to 5 (1 = Severe issues, 3 = Passable/Basic, 5 = Exceptional) with timestamped evidence:
    1. **Audio & Visual Clarity:** Is the voice crisp without background noise, echo, or mumbling? Are slides/screen text sharp and readable?
    2. **Pacing & Vocal Energy:** Does the instructor vary their tone and speak at a clear pace, or is it monotone, rushed, or filled with long dead air / "ums"?
    3. **Instructional Structure:** Is there a clear learning goal upfront, logical step-by-step progression, and a summary?
    4. **Concept Explanation & Examples:** Does the instructor explain *why* things work using concrete examples, or just read off slides/code mechanically?
    5. **Engagement & Clarity Checks:** Does the speaker anticipate confusion, highlight key takeaways, or prompt active thinking?

    Step 2: Apply these strict classification rules based on the Total Score (out of 25):
    - **Poor (5–11 points):** Hard to follow, muffled audio, unreadable screen, disorganized, or purely reading slides in a monotone voice. (AUTOMATIC DOWNGRADE: Any video with a 1 or 2 in Audio/Visual Clarity cannot exceed "Average").
    - **Average (12–16 points):** Understandable content, but lacks structure, has flat/monotone delivery, noticeable filler/dead air, or weak examples.
    - **Good (17–21 points):** Clear audio/visuals, well-structured, engaging delivery, and solid examples with only minor flaws.
    - **Excellent (22–25 points):** Studio-grade clarity, captivating pacing, crystal-clear explanations, and zero major instructional gaps.

    Output your report in this exact markdown format:

    ### Scorecard Breakdown
    - **Audio & Visual Clarity:** [X/5] — [Specific observation with timestamp]
    - **Pacing & Vocal Energy:** [X/5] — [Specific observation with timestamp]
    - **Instructional Structure:** [X/5] — [Specific observation with timestamp]
    - **Concept Explanation & Examples:** [X/5] — [Specific observation with timestamp]
    - **Engagement & Clarity Checks:** [X/5] — [Specific observation with timestamp]
    - **Total Score:** [XX/25]

    ### Overall Quality Rating: [Poor / Average / Good / Excellent — MUST match the Total Score rule above]

    ### Key Strengths & Flaws (Timestamped)
    - [Provide 3–4 bullet points quoting exact moments or timestamps showing both what worked and what hurt learning]

    ### Top 2 Actionable Fixes
    - [2 specific changes the instructor should make next time]
    """


    # 4. Generate assessment using Gemini 2.5 Flash
    # 4. Generate assessment with low temperature for strict, analytical grading
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=[uploaded_gemini_file, prompt],
        config=types.GenerateContentConfig(
        temperature=0.2,
    ),
    )

    return response.text

  except Exception as e:
    return f"❌ Error processing recording: {str(e)}"

  finally:
    # Clean up temporary local file and remote Gemini file
    if temp_file_path and os.path.exists(temp_file_path):
      os.remove(temp_file_path)
    if uploaded_gemini_file:
      try:
        client.files.delete(name=uploaded_gemini_file.name)
      except Exception:
        pass


# 5. Build the Gradio UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
  gr.Markdown("# 🎓 Class Recording Quality Evaluator")
  gr.Markdown(
      "Upload a class recording (MP4, MP3, WAV, M4A) or paste a direct file"
      " link to get an evidence-based quality assessment."
  )

  with gr.Row():
    with gr.Column(scale=1):
      file_input = gr.File(
          label="Option 1: Upload Recording (Audio or Video)",
          file_types=["audio", "video"],
      )
      url_input = gr.Textbox(
          label="Option 2: Direct Media URL",
          placeholder="https://example.com",
      )
      submit_btn = gr.Button("Analyze Recording", variant="primary")

    with gr.Column(scale=2):
      output_box = gr.Markdown(
          label="Assessment Report",
          value="*Your evaluation report will appear here...*",
           min_height=450, 
      )

  submit_btn.click(
      fn=evaluate_class_recording,
      inputs=[file_input, url_input],
      outputs=output_box,
  )

if __name__ == "__main__":
  demo.launch()
