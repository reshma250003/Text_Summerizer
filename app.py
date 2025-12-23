import streamlit as st
from google import genai
from dotenv import load_dotenv
import os
from textblob import TextBlob
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import unicodedata
import tempfile
import PyPDF2
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image
from io import BytesIO

# Download VADER lexicon if not present
nltk.download('vader_lexicon', quiet=True)

def extract_speakers(transcript):
    speakers = {}
    lines = transcript.split('\n')
    current_speaker = None
    speaker_pattern = re.compile(r'^([A-Za-z\s]+?):\s*(.*)$')  # Match "Name: text"
    for line in lines:
        line = line.strip()
        match = speaker_pattern.match(line)
        if match:
            speaker = match.group(1).strip()
            text = match.group(2).strip()
            if speaker not in speakers:
                speakers[speaker] = []
            speakers[speaker].append(text)
            current_speaker = speaker
        else:
            if current_speaker and line:
                speakers[current_speaker].append(line)
    # Join texts
    for s in speakers:
        speakers[s] = ' '.join(speakers[s])
    return speakers

def generate_pdf(text, image_path=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('# '):
            p = Paragraph(line[2:], styles['Heading1'])
        elif line.startswith('## '):
            p = Paragraph(line[3:], styles['Heading2'])
        else:
            p = Paragraph(line, styles['Normal'])
        story.append(p)
        story.append(Spacer(1, 12))
    if image_path:
        story.append(PageBreak())
        story.append(Paragraph("Sentiment Analysis Visualization", styles['Heading2']))
        story.append(Spacer(1, 12))
        img = Image(image_path, width=400, height=300)
        story.append(img)
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found in environment variables.")
    st.stop()

# Streamlit UI
st.title("AI Meeting Summarizer")
st.write("Upload a transcript file (.txt or .pdf) or paste text to generate a structured summary.")

uploaded_file = st.file_uploader("Upload transcript file", type=["txt", "pdf"])
user_text_input = st.text_area("Or enter meeting transcript:")

user_text = ""
if uploaded_file is not None:
    if uploaded_file.type == "text/plain":
        user_text = uploaded_file.read().decode("utf-8")
    elif uploaded_file.type == "application/pdf":
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            user_text += page.extract_text()
    else:
        st.error("Unsupported file type. Please upload .txt or .pdf.")
        st.stop()
elif user_text_input.strip():
    user_text = user_text_input
else:
    st.info("Please upload a file or enter text to proceed.")
    st.stop()

if st.button("Generate Summary") and user_text.strip():

    client = genai.Client(api_key=api_key)

    prompt = f"""
    You are an AI meeting assistant.

    From the following meeting transcript:

    1. Extract the meeting name (if available).
    2. Generate a meeting agenda (2–3 sentences).
    3. Extract 5–7 key discussion points.
    4. Extract meeting details including:
       - Meeting Date
       - Meeting Time
       - Platform (if mentioned)
       - Organizer details
       - Names of all participants/attendees
       - Total number of participants/attendees
    5. Provide speaker-wise summaries: Identify each speaker (by name or label) and provide a concise summary of their key contributions and statements.

    IMPORTANT RULES:
    - If any field is not available, use "N/A".
    - Do NOT infer missing information.
    - Output in a structured plain text format with markdown headings.
    - Use # for main headings (e.g., # Meeting Name), ## for subheadings (e.g., ## Meeting Agenda), and - for lists.
    - Separate sections clearly.

    MEETING TRANSCRIPT:
    {user_text}
    """

    with st.spinner("Analyzing meeting transcript..."):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "temperature": 0.2
                }
            )
        except Exception as e:
            st.error(f"API Error: {str(e)}. Please try again later.")
            st.stop()

    # Display the response
    st.markdown(response.text)

    # Sentiment Analysis
    sia = SentimentIntensityAnalyzer()
    speakers = extract_speakers(user_text)
    sentiments = {}
    polarities = {}
    for speaker, text in speakers.items():
        scores = sia.polarity_scores(text)
        polarity = scores['compound']
        polarities[speaker] = polarity
        if polarity > 0.05:
            sent = 'Positive'
        elif polarity < -0.05:
            sent = 'Negative'
        else:
            sent = 'Neutral'
        sentiments[speaker] = sent

    overall_scores = sia.polarity_scores(user_text)
    overall_polarity = overall_scores['compound']
    if overall_polarity > 0.05:
        overall_sent = 'Positive'
    elif overall_polarity < -0.05:
        overall_sent = 'Negative'
    else:
        overall_sent = 'Neutral'

    sentiment_text = f"## Sentiment Analysis\n\nOverall Sentiment: {overall_sent}\n\nSpeaker Sentiments:\n"
    for s, sent in sentiments.items():
        sentiment_text += f"- {s}: {sent}\n"

    st.markdown(sentiment_text)

    # Sentiment Graph
    st.subheader("Sentiment Analysis Visualization")
    data = []
    for speaker, polarity in polarities.items():
        sent = sentiments[speaker]
        data.append({'Speaker': speaker, 'Polarity': polarity, 'Sentiment': sent})
    df = pd.DataFrame(data)
    fig = px.bar(df, x='Polarity', y='Speaker', orientation='h', color='Sentiment', 
                 color_discrete_map={'Positive': 'green', 'Negative': 'red', 'Neutral': 'blue'},
                 title='Sentiment Scores by Speaker')
    st.plotly_chart(fig)

    # Save the chart image for PDF
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        fig.write_image(tmp_file.name)
        image_path = tmp_file.name

    # PDF download with sentiment and chart
    full_text = response.text + "\n\n" + sentiment_text
    pdf_data = generate_pdf(full_text, image_path)
    st.download_button(
        label="Download as PDF",
        data=pdf_data,
        file_name="meeting_summary.pdf",
        mime="application/pdf"
    )

    # Clean up temp file
    os.unlink(image_path)
