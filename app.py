import streamlit as st
import pickle
import uuid

# =====================================================
# CONFIG
# =====================================================
st.set_page_config(page_title="AI Toxic Comment Detection", layout="wide")

# =====================================================
# SESSION STATE
# =====================================================
if "comments" not in st.session_state:
    st.session_state.comments = []

if "auto_mode" not in st.session_state:
    st.session_state.auto_mode = False

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_pipeline():
    with open("best_logistic_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_pipeline()

# =====================================================
# STYLE (Glass Premium UI)
# =====================================================
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
}

/* Navbar */
.navbar {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 20px;
    backdrop-filter: blur(15px);
    margin-bottom: 25px;
}

/* Glass Card */
.glass-card {
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(25px);
    padding: 30px;
    border-radius: 25px;
    box-shadow: 0 8px 40px rgba(0,0,0,0.4);
}

/* Classification Box */
.class-box {
    padding: 20px;
    border-radius: 18px;
    font-weight: 600;
}

/* Feed */
.feed-container {
    max-height: 400px;
    overflow-y: auto;
    padding-right: 10px;
}

.comment-card {
    padding: 18px;
    border-radius: 15px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.green { background: #2e7d32; color: white; }
.yellow { background: #fbc02d; color: black; }
.orange { background: #f57c00; color: white; }
.red { background: #d32f2f; color: white; }

</style>
""", unsafe_allow_html=True)

# =====================================================
# NAVBAR
# =====================================================
col1, col2 = st.columns([8,2])

with col1:
    st.markdown("## 🛑 AI Toxic Comment Detection Dashboard")

with col2:
    st.session_state.auto_mode = st.toggle(
        "Auto Moderation Mode",
        value=st.session_state.auto_mode
    )

# =====================================================
# LOGIC
# =====================================================
def get_label(predicted_label):
    if predicted_label == 0:
        return "Allow", "green"
    elif predicted_label == 1:
        return "Low Warning", "yellow"
    elif predicted_label == 2:
        return "Medium Warning", "orange"
    elif predicted_label == 3:
        return "Block", "red"
    else:
        return "Unknown", "gray" # Fallback for unexpected labels

# =====================================================
# MAIN GLASS CARD
# =====================================================
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

colA, colB = st.columns([2,1])

with colA:
    user_text = st.text_input("Enter Comment", "")

    analyze = st.button("Analyze Comment")

with colB:
    result_placeholder = st.empty()

if analyze and user_text.strip():

    # The model predicts one of the four labels (0, 1, 2, 3)
    predicted_label = model.predict([user_text])[0]
    label_text, color_class = get_label(predicted_label)

    # Display classification box
    result_placeholder.markdown(
        f"""
        <div class="class-box {color_class}">
        Classification: {label_text} (Label {predicted_label})
        </div>
        """,
        unsafe_allow_html=True
    )

    # Moderation Logic
    if st.session_state.auto_mode and label_text == "Block":
        st.error("Comment blocked by moderation.")
    else:
        st.session_state.comments.append({
            "id": str(uuid.uuid4()),
            "text": user_text,
            "predicted_label": predicted_label,
            "label": label_text,
            "color": color_class
        })

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("### 💬 Comment Feed (Session-based)")

st.markdown('<div class="feed-container">', unsafe_allow_html=True)

for i, comment in enumerate(st.session_state.comments):

    colX, colY = st.columns([10,1])

    with colX:
        st.markdown(
            f"""
            <div class="comment-card {comment['color']}">
                <div>
                    <b>{comment['text']}</b><br>
                    <small>{comment['label']} | Label {comment['predicted_label']}</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with colY:
        if st.button("🗑", key=comment["id"]):
            st.session_state.comments.pop(i)
            st.rerun()

st.markdown("</div>", unsafe_allow_html=True)