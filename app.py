import os
import tempfile
import time
from dotenv import load_dotenv
from google import genai
import gradio as gr
import requests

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

    # 3. Prompt Gemini for structured, specific evaluation
    prompt = """
        You are an expert instructional coach evaluating a class recording. 
        Analyze the audio and visual (if video) delivery, pacing, clarity, student engagement, and instructional structure.

        Provide your evaluation in the following exact format:

        ### Overall Quality Rating: [Choose ONLY one: Poor, Average, Good, or Excellent]

        ### Key Observations
        Provide 4 to 5 specific, evidence-backed observations from the recording. 
        - Reference exact moments, timestamps (e.g., [01:15]), or direct quotes from the speaker.
        - Avoid generic praise or vague criticism. Explain *why* a moment worked well or caused confusion.

        ### Actionable Recommendations
        Give 2 concrete, practical improvements the instructor can apply in their next session based directly on what occurred in this recording.
        """

    # 4. Generate assessment using Gemini 2.5 Flash
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=[uploaded_gemini_file, prompt]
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
