import streamlit as st
from google import genai
from dotenv import load_dotenv
import os
from fpdf import FPDF
from textblob import TextBlob
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import unicodedata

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

def generate_pdf(text):
    # Clean text to remove non-ASCII characters
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    # Split text into lines
    lines = text.split('\n')
    for line in lines:
        # Handle headings: if starts with #, make bold and larger
        if line.startswith('# '):
            pdf.set_font("Arial", 'B', 16)
            pdf.multi_cell(0, 10, txt=line[2:])  # remove #
        elif line.startswith('## '):
            pdf.set_font("Arial", 'B', 14)
            pdf.multi_cell(0, 10, txt=line[3:])
        else:
            pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, txt=line)
    return pdf.output(dest='S')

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
    2. Generate a concise overall summary (2–3 sentences).
    3. Extract 5–7 key discussion points.
    4. Extract the meeting agenda including main agenda items (if available).
    5. Extract other meeting metadata including:
       - Meeting Date
       - Meeting Time
       - Platform (if mentioned)
       - Organizer details
       - Names of all participants/attendees
       - Total number of participants/attendees
    6. Provide speaker-wise summaries: Identify each speaker (by name or label) and provide a concise summary of their key contributions and statements.

    IMPORTANT RULES:
    - If any field is not available, use "N/A".
    - Do NOT infer missing information.
    - Output in a structured plain text format with markdown headings.
    - Use # for main headings (e.g., # Meeting Name), ## for subheadings (e.g., ## Summary), and - for lists.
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

    # PDF download with sentiment
    full_text = response.text + "\n\n" + sentiment_text
    pdf_data = generate_pdf(full_text)
    st.download_button(
        label="Download as PDF",
        data=pdf_data,
        file_name="meeting_summary.pdf",
        mime="application/pdf"
    )
