# Import required Python libraries
import sys
from pathlib import Path

# Get the main project folder (Build_1)
BASE_DIR = Path(__file__).resolve().parent.parent

# Add the project folder to Python's search path
sys.path.insert(0, str(BASE_DIR))

# Import Streamlit and backend
import streamlit as st
from backend import backend_v2

# Configure the Streamlit page
st.set_page_config(
    page_title="TNAU Paddy Scheme Assistant",
    page_icon="🌾",
    layout="wide"
)
# Customise application appearance
st.markdown("""
<style>

    /* Main application background */
    .stApp {
        background-color: #F7FAF5;
    }

    /* Sidebar background */
    [data-testid="stSidebar"] {
        background-color: #EAF5E5;
    }
    /* Sidebar headings */

    [data-testid="stSidebar"] h2 {

        font-size: 32px !important;

    }

/* Sidebar navigation and labels */

    [data-testid="stSidebar"] label,

    [data-testid="stSidebar"] p {

        font-size: 19px !important;

    }

/* Sidebar radio options */

    [data-testid="stSidebar"] div[role="radiogroup"] label {

        font-size: 19px !important;

    }
/* Increase sidebar text readability */
    [data-testid="stSidebar"] .stMarkdown p {
        font-size: 20px !important;
    }

/* Make sidebar section headings prominent */
    [data-testid="stSidebar"] h3 {
        font-size: 20px !important;
        color: #14532D !important;
    }
/* Main dashboard header */
.main-header {
    background: linear-gradient(
        110deg,
        #ffffff 45%,
        #e5f2df 100%
    );

    padding: 35px;
    border-radius: 20px;
    border: 1px solid #d7e7d0;
    margin-bottom: 25px;
}

/* Main heading */
.main-header h1 {
    color: #14532D;
    font-size: 34px;
    font-weight: 800;
}

/* Description */
.main-header p {
    color: #526b58;
    font-size: 16px;
}

/* Information badges */
.header-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 20px;
}

.header-badges span {
    background: #edf7e9;
    color: #205b31;
    border: 1px solid #cfe3c7;
    padding: 10px 15px;
    border-radius: 25px;
    font-size: 18px;
    font-weight: 800;
}

</style>
""", unsafe_allow_html=True)
# Sidebar design
with st.sidebar:
   

    st.markdown("""
        <h2 style="color: #14532D;">
            🌾 TNAU Agritech
        </h2>

        <p style="color: #52745A;">
            Paddy Scheme Assistant
        </p>
    """, unsafe_allow_html=True)

##    st.markdown("---")

##    selected_page = st.radio(
##        "Navigation",
##        [
##            "💬 Chat Assistant",
##            "🕸️ Knowledge Graph",
##            "📄 Documents (MD)",
##            "ℹ️ About & Workflow"
##        ]
##    )

    st.markdown("---")

    st.markdown("### ⚙️ Retrieval Settings")

    answer_mode = st.radio(
        "Answer Source",
        [
            "Traditional RAG",
            "Knowledge Graph",
            "Hybrid (Both)"
        ],
        index=2
    )
    st.markdown("---")

    st.markdown("### 🔍 Search Configuration")

    chunk_size = st.slider(
        "Chunk Size",
        min_value=300,
        max_value=3000,
        value=1500,
        step=100
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        value=200,
        step=50
    )

    top_k = st.slider(
        "Top-K Vector Results",
        min_value=1,
        max_value=10,
        value=4
    )

 ##   kg_hops = st.slider(
 ##       "Knowledge Graph Search Hops",
 ##       min_value=1,
 ##       max_value=4,
 ##       value=2
 ##   )
    st.markdown("---")

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = [

                {
                    "role": "assistant",
                    "content": "Vanakkam! 🌾 Welcome to TNAU Paddy Scheme Assistant. Ask me anything about agricultural schemes, subsidies and eligibility."
                }
            ]

        st.rerun()

# Main dashboard header

header_html = """
<div class="main-header">
    <h1>🌾 TNAU Paddy Scheme Assistant</h1>

    <p>
        Your intelligent assistant for Tamil Nadu agricultural schemes,
        subsidies, eligibility and farmer support.
    </p>

    <div class="header-badges">
        <span>🔗 Hybrid RAG – Vector + Knowledge Graph</span>
        <span>🌐 English | தமிழ் | Tanglish</span>
        <span>📄 Source: TNAU Agritech Portal</span>
    </div>
</div>
"""

st.html(header_html)
# Quick question section

st.markdown("### 🚀 Try a quick question")

quick_questions = [
    "🌱 What subsidies are available for paddy?",
    "👨‍🌾 Who is eligible for these schemes?",
    "🚜 Which machinery is covered under subsidy?",
    "☎️ Whom should I contact in my district?"
]

columns = st.columns(4)

selected_question = None

for column, question in zip(columns, quick_questions):

    with column:

        if st.button(question, use_container_width=True):
            selected_question = question
# Chat interface

st.markdown("---")

st.markdown("### 💬 Ask your question")

user_question = st.chat_input(
    "Ask about TNAU paddy schemes in English, தமிழ், or Tanglish..."
)
# Initialise chat history

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Vanakkam! 🌾 Welcome to TNAU Paddy Scheme Assistant. Ask me anything about agricultural schemes, subsidies and eligibility."
        }
    ]


# Display existing chat messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if "source" in message:

            st.caption(f"🔍 Selected retrieval mode: {message['source']}")


# Capture user question from chat input or quick question button

question = user_question or selected_question

if question:

    # Store user question

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    # ==========================================

    # CONNECT STREAMLIT WITH BACKEND

    # ==========================================

    # Show a loading message while processing

    with st.spinner("🌾 Searching agricultural schemes..."):

        try:

            # Send question to backend

            answer, actual_source = backend_v2.process_question(

                question,

                answer_mode,

                top_k

            )

            # Store the actual AI-generated answer

            st.session_state.messages.append({

                "role": "assistant",

                "content": answer,

                "source": actual_source

            })

        except Exception as error:

            st.session_state.messages.append({

                "role": "assistant",

                "content": f"Sorry, something went wrong: {error}"

            })

    st.rerun()






