import html
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request
from dotenv import load_dotenv
from google import genai
from google.genai import types
import gradio as gr
from pydantic import BaseModel, Field
import spaces  # <-- 1. Add this import


# 2. Add this dummy function so ZeroGPU startup check succeeds
@spaces.GPU
def _zerogpu_keepalive():
  pass

# Load .env locally if present; safely works with Hugging Face Secrets too
env_path = Path(__file__).parent / ".env"
if env_path.exists():
  load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
  raise ValueError(
      "GEMINI_API_KEY not found. Add it to .env locally or Space Secrets on"
      " Hugging Face."
  )

client = genai.Client(api_key=api_key)


# --- Pydantic Schema for Structured Report Cards ---
class DimensionScore(BaseModel):
  name: str = Field(
      description=(
          "One of: Audio & Visual Clarity, Pacing & Vocal Energy, Instructional"
          " Structure, Concept Explanation & Examples, Engagement & Clarity"
          " Checks"
      )
  )
  score: int = Field(description="Score from 1 to 5")
  observation: str = Field(
      description="Specific observation starting with timestamp like 'At 07:23,'"
  )


class EvidenceItem(BaseModel):
  timestamp: str = Field(description="Timestamp in MM:SS format, e.g., 07:23")
  type: str = Field(description="Strictly 'Strength' or 'Flaw'")
  description: str = Field(
      description="Specific evidence-backed observation from that moment"
  )


class QualityAssessment(BaseModel):
  overall_rating: str = Field(
      description="Strictly one of: Poor, Average, Good, Excellent"
  )
  headline: str = Field(
      description=(
          "Short editorial summary headline, e.g., 'Room to improve. A clear"
          " path forward.'"
      )
  )
  total_score: int = Field(
      description="Sum of the 5 dimension scores (out of 25)"
  )
  dimensions: list[DimensionScore] = Field(
      description="Exactly 5 scored dimensions"
  )
  evidence: list[EvidenceItem] = Field(
      description="4 timestamped strengths and flaws"
  )
  actionable_fixes: list[str] = Field(
      description="Top 2 concrete, practical improvements"
  )


def download_from_url(url: str) -> str:
  """Downloads a direct audio/video file from a URL to a temporary local path."""
  ext = os.path.splitext(url.split("?")[0])[1] or ".mp4"
  tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
  tmp.close()
  urllib.request.urlretrieve(url, tmp.name)
  return tmp.name


def render_placeholder_html() -> str:
  return """
    <div class="qc-card qc-empty-state">
        <div class="qc-empty-icon">📊</div>
        <h3>Ready to evaluate your recording</h3>
        <p>Upload a class recording or paste a direct media URL on the left, then click <strong>Analyze Recording</strong> to generate your 5-dimension scorecard.</p>
    </div>
    """


def render_error_html(message: str) -> str:
  return f"""
    <div class="qc-card qc-error-state">
        <strong>⚠️ Unable to Complete Assessment</strong>
        <p>{html.escape(message)}</p>
    </div>
    """


def render_assessment_html(data: QualityAssessment) -> str:
  rating = data.overall_rating.strip().capitalize()
  rating_colors = {
      "Poor": ("#fef2f2", "#dc2626", "#fecaca"),
      "Average": ("#fffbeb", "#d97706", "#fde68a"),
      "Good": ("#ecfdf5", "#059669", "#a7f3d0"),
      "Excellent": ("#f0fdf4", "#15803d", "#bbf7d0"),
  }
  bg_col, text_col, border_col = rating_colors.get(
      rating, ("#fffbeb", "#d97706", "#fde68a")
  )

  # Build 5 dimension rows with 5-segment pill bars
  dim_rows_html = ""
  for dim in data.dimensions:
    score_val = max(1, min(5, int(dim.score)))
    segments = ""
    for i in range(1, 6):
      active_cls = "qc-seg-active" if i <= score_val else "qc-seg-inactive"
      segments += f'<span class="qc-seg {active_cls}"></span>'

    dim_rows_html += f"""
        <div class="qc-dim-row">
            <div class="qc-dim-text">
                <div class="qc-dim-title">{html.escape(dim.name)}</div>
                <div class="qc-dim-desc">{html.escape(dim.observation)}</div>
            </div>
            <div class="qc-dim-score-col">
                <span class="qc-dim-num">{score_val}/5</span>
                <div class="qc-seg-bar">{segments}</div>
            </div>
        </div>
        """

  # Build Timestamped Strengths & Flaws rows
  ev_rows_html = ""
  for item in data.evidence:
    is_strength = item.type.strip().lower() == "strength"
    badge_cls = "qc-badge-strength" if is_strength else "qc-badge-flaw"
    badge_label = "Strength" if is_strength else "Flaw"
    ev_rows_html += f"""
        <div class="qc-ev-row">
            <span class="qc-time-pill">{html.escape(item.timestamp)}</span>
            <span class="qc-type-pill {badge_cls}">{badge_label}</span>
            <span class="qc-ev-text">{html.escape(item.description)}</span>
        </div>
        """

  # Build Top 2 Actionable Fixes
  fixes_html = ""
  for idx, fix in enumerate(data.actionable_fixes[:2], start=1):
    fixes_html += f"""
        <div class="qc-fix-row">
            <span class="qc-fix-num">{idx}</span>
            <span class="qc-fix-text">{html.escape(fix)}</span>
        </div>
        """

  return f"""
    <div class="qc-results-stack">
        <!-- Summary Header Card -->
        <div class="qc-card qc-summary-card">
            <div class="qc-summary-left">
                <div class="qc-kicker">ASSESSMENT RESULTS</div>
                <h2 class="qc-summary-headline">{html.escape(data.headline)}</h2>
                <div class="qc-summary-meta">
                    <span class="qc-rating-pill" style="background:{bg_col}; color:{text_col}; border:1px solid {border_col};">
                        Overall rating: {html.escape(rating)}
                    </span>
                    <span class="qc-dim-count">5 dimensions evaluated</span>
                </div>
            </div>
            <div class="qc-summary-right">
                <div class="qc-big-score">{data.total_score} <span class="qc-big-denom">/ 25</span></div>
                <div class="qc-total-label">TOTAL SCORE</div>
            </div>
        </div>

        <!-- Scorecard Breakdown Card -->
        <div class="qc-card">
            <div class="qc-card-header">
                <h3>Scorecard breakdown</h3>
                <span class="qc-card-sub">SCORE / 5</span>
            </div>
            <div class="qc-dim-list">
                {dim_rows_html}
            </div>
        </div>

        <!-- Key Strengths & Flaws Card -->
        <div class="qc-card">
            <div class="qc-card-header">
                <h3>Key strengths &amp; flaws</h3>
                <span class="qc-card-sub">TIMESTAMPED EVIDENCE</span>
            </div>
            <div class="qc-ev-list">
                {ev_rows_html}
            </div>
        </div>

        <!-- Top 2 Actionable Fixes Card -->
        <div class="qc-card">
            <div class="qc-card-header">
                <h3>Top 2 actionable fixes</h3>
            </div>
            <div class="qc-fix-list">
                {fixes_html}
            </div>
        </div>
    </div>
    """


def evaluate_class_recording(uploaded_file, media_url,course_level, transcript_text):
  temp_file_path = None
  uploaded_gemini_file = None

  try:
    if uploaded_file is not None:
      file_path = uploaded_file
      source_name = os.path.basename(str(file_path)) or "Uploaded recording"
    elif media_url and media_url.strip():
      temp_file_path = download_from_url(media_url.strip())
      file_path = temp_file_path
      source_name = os.path.basename(media_url.split("?")[0]) or "URL Media"
    else:
      return render_error_html(
          "Please upload a class recording or provide a direct media link."
      )

     # Determine target level from dropdown or filename
    if course_level and course_level != "Auto-detect from filename":
      level_context = f"Explicitly specified level: {course_level}"
    else:
      level_context = f"Infer level from filename '{source_name}' (e.g., Beginner, Intermediate, Advanced) or content."

    transcript_section = ""
    if transcript_text and transcript_text.strip():
      transcript_section = f"""
        PROVIDED TRANSCRIPT (Use this to verify exact quotes, jargon density, and filler words alongside the video/audio):
        \"\"\"
        {transcript_text.strip()}
        \"\"\"
        """

    uploaded_gemini_file = client.files.upload(file=file_path)

    while uploaded_gemini_file.state.name == "PROCESSING":
      time.sleep(2)
      uploaded_gemini_file = client.files.get(name=uploaded_gemini_file.name)

    if uploaded_gemini_file.state.name == "FAILED":
      return render_error_html(
          "Failed to process the media file. Ensure it is a valid audio or"
          " video format."
      )

     # 3. Strict, calibrated rubric prompt (forces flaws & sub-scores BEFORE the final label)
    prompt = """
    You are a strict instructional quality auditor evaluating a class recording. 
    Grade fairly and objectively based on real-world teaching standards rather than studio perfection. Distinguish clearly across all four tiers: use "Poor" only when severe audio, visual, or structural issues genuinely prevent learning; use "Average" for understandable but unpolished or monotone delivery; use "Good" for clear, well-structured lessons that effectively teach the concept despite minor flaws; and reserve "Excellent" for standout, highly engaging instruction.
    
    RECORDING CONTEXT:
    - File/Source Name: {source_name}
    - Target Audience Level: {course_level}
    {transcript_section}

    LEVEL CALIBRATION RULES:
    - **Beginner:** Look for helpful analogies, clear step-by-step explanations, and accessible language; only deduct points if unexplained jargon or rushed pacing makes it genuinely hard for a newcomer to follow.
    - **Intermediate / Advanced:** Reward practical reasoning, real-world context, and technical depth; only deduct points if excessive time is spent repeating basic 101 definitions.

    Step 1: Score each of the following 5 criteria from 1 to 5 based on realistic online classroom standards (1 = Major barriers to learning, 2 = Needs work, 3 = Solid/Competent, 4 = Good/Effective, 5 = Exceptional):
    1. **Audio & Visual Clarity:** Can the speaker be heard and understood comfortably, and are the slides/screen legible? (Minor room echo or standard webcam/mic quality is acceptable as long as content is clear.)
    2. **Pacing & Vocal Energy:** Is the speaking speed comfortable to follow with a steady, natural tone? (Natural pauses or occasional filler words are normal; only penalize if noticeably rushed, sluggish, or distracting.)
    3. **Instructional Structure:** Does the lesson flow logically from one point to the next with a clear topic focus? (A formal recap is a bonus, not mandatory, if the progression makes sense.)
    4. **Concept Explanation & Examples:** Does the instructor explain ideas clearly and illustrate them with relevant examples or walkthroughs rather than only reading text verbatim?
    5. **Engagement & Clarity Checks:** Does the speaker highlight important takeaways, clarify tricky parts, or maintain an approachable, learner-friendly presence?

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
        response_mime_type="application/json",
        response_schema=QualityAssessment,
    ),
    )

    assessment = QualityAssessment.model_validate_json(response.text)
    return render_assessment_html(assessment)
  except Exception as e:
    return render_error_html(f"Error processing recording: {str(e)}")
  finally:
    if temp_file_path and os.path.exists(temp_file_path):
     os.remove(temp_file_path)
    if uploaded_gemini_file:
         try:
           client.files.delete(name=uploaded_gemini_file.name)
         except Exception:
           pass


# --- Build the QualChecker Gradio Interface ---

with gr.Blocks(
    title="QualChecker — Class Recording Evaluator"
) as demo:
    # Top Navbar
    gr.HTML("""
✓
QualChecker
WORKSPACE

Recording evaluator
How it works
Help

Better recordings. Better learning.
Upload a class recording or paste a direct media link for an evidence-based quality assessment.
✓ Evidence-based insights
""")

    # Main Two-Column Workspace
    with gr.Row(equal_height=False):
        # Left Column (Inputs & Info Card)
        with gr.Column(scale=1, min_width=320):
            with gr.Group(elem_classes=["qc-left-card"]):
                gr.HTML("""
Your recording
Choose one way to add your media.
""")
                file_input = gr.File(
                    label="Upload audio or video (MP4, MP3, WAV, M4A)",
                    file_types=["audio", "video"],
                )
                gr.HTML("or use a direct media URL")
                url_input = gr.Textbox(
                    show_label=False,
                    placeholder="example.com",
                )
                level_input = gr.Dropdown(
                choices=["Beginner", "Intermediate", "Advanced"],
                value="Beginner",
                label="Course Level (Calibrates Rubric)",
                )
                transcript_input = gr.Textbox(
                    label="Video Transcript (Optional — improves quote accuracy)",
                    placeholder="Paste transcript text here if available...",
                    max_lines=80,
                    lines=4,                    
                )
                submit_btn = gr.Button(
                    "Analyze Recording  →",
                    variant="primary",
                    elem_classes=["qc-analyze-btn"],
                )
                gr.HTML("""

☑ A clearer view of quality
Every assessment looks at five dimensions of the learning experience:
• Audio & visual clarity
• Pacing & vocal energy
• Instructional structure
• Concept explanation & examples
• Engagement & clarity checks
""")

        # Right Column (Structured Scorecard Dashboard)
        with gr.Column(scale=2, min_width=560):
            output_dashboard = gr.HTML(value=render_placeholder_html())

    # Footer
    gr.HTML("""
QualChecker    Turn every recording into a better learning experience.
AI-assisted assessment · Review insights before taking action
""")

    submit_btn.click(
        fn=evaluate_class_recording,
        inputs=[file_input, url_input, level_input, transcript_input],
        outputs=output_dashboard,
    )

if __name__ == "__main__":
    demo.launch()

 
